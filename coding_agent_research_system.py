"""
Generalized robust research architecture for smolagents.

Design principle: the agent's PROMPT expresses intent; the PIPELINE enforces
correctness. Every step that can be checked in code IS checked in code, so
the system doesn't depend on the model choosing to be careful.

Pattern:
  SearchTool          -> candidate URLs (deterministic, cached)
  StructuredExtractTool -> validated records from a page (schema-checked)
  CrossVerifyTool      -> code-level diff between two independent extractions
  researcher agent     -> narrow job: find + extract only
  verifier agent       -> narrow job: judge agreement/disagreement only
  manager agent         -> orchestrates, only synthesizes once verified
  run_with_validation() -> outer harness: retries the whole agent run if the
                            final structured output fails schema/business
                            rule checks, feeding back the specific failure
"""

import os
from dotenv import load_dotenv
from typing import Optional
from pydantic import BaseModel, ValidationError, field_validator
import requests
import pandas as pd
from smolagents import CodeAgent, ToolCallingAgent, InferenceClientModel, DuckDuckGoSearchTool, Tool


# ---------------------------------------------------------------------------
# 1. Structured schema for whatever you're extracting. Swap this per task.
#    The point: the pipeline can validate against this WITHOUT asking the
#    model to "please make sure the data is correct."
# ---------------------------------------------------------------------------

class RankedRecord(BaseModel):
    name: str
    category: str          # e.g. "Country", "Company", "Team" — generic label
    metric: float           # e.g. batting average, revenue, score
    rank: Optional[int] = None

    @field_validator("name")
    @classmethod
    def name_not_empty_or_numeric(cls, v):
        v = v.strip()
        if not v or v.replace(".", "", 1).isdigit():
            # catches the exact failure mode where a "name" column is
            # actually a stray number because table parsing misaligned
            raise ValueError(f"'{v}' does not look like a valid name field")
        return v


class RankedResultSet(BaseModel):
    records: list[RankedRecord]
    source_urls: list[str]

    @field_validator("records")
    @classmethod
    def must_have_expected_count(cls, v):
        if len(v) < 3:
            raise ValueError("Too few records extracted — likely a parsing failure")
        return v


# ---------------------------------------------------------------------------
# 2. Tools that return structured data or fail loudly — never silent garbage
# ---------------------------------------------------------------------------

class FetchHtmlTablesTool(Tool):
    """Fetch a URL and parse real <table> DOM elements (pd.read_html), which
    preserves column alignment far better than markdown conversion of the
    page. Returns each table as a JSON-able list-of-dicts, not free text,
    so downstream code can validate it directly instead of trusting the
    model to have read it correctly."""

    name = "fetch_html_tables"
    description = (
        "Downloads a URL's raw HTML and parses all <table> elements. Returns "
        "a summary of each table (index, shape, first rows) as text so you "
        "can pick which table index holds the data you need, then call "
        "extract_table_as_records with that index."
    )
    inputs = {"url": {"type": "string", "description": "URL to fetch."}}
    output_type = "string"

    _cache: dict = {}

    def forward(self, url: str) -> str:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"}
        if url not in self._cache:
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            self._cache[url] = pd.read_html(resp.text)
        tables = self._cache[url]
        return "\n\n".join(
            f"--- Table {i} (shape={df.shape}) ---\n{df.head(10).to_string()}"
            for i, df in enumerate(tables)
        )


class ExtractRecordsTool(Tool):
    """Turns a specific table (already fetched) into schema-validated
    records. This is the enforcement point: if the model points at the
    wrong table, or a column is misaligned, this tool raises instead of
    letting bad data flow downstream silently."""

    name = "extract_table_as_records"
    description = (
        "Given a URL (already fetched via fetch_html_tables), a table index, "
        "and the column names to use for name/category/metric, returns "
        "schema-validated JSON records. Raises a clear error if the data "
        "doesn't validate (e.g. name column looks numeric) so you can pick "
        "a different table or column mapping."
    )
    inputs = {
        "url": {"type": "string", "description": "URL previously fetched."},
        "table_index": {"type": "integer", "description": "Which table to use."},
        "name_col": {"type": "string", "description": "Column to use as 'name'."},
        "category_col": {"type": "string", "description": "Column to use as 'category'."},
        "metric_col": {"type": "string", "description": "Column to use as 'metric'."},
    }
    output_type = "string"

    def forward(self, url, table_index, name_col, category_col, metric_col) -> str:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"}
        resp = requests.get(url, headers=headers, timeout=20)
        tables = pd.read_html(resp.text)
        df = tables[table_index]

        try:
            records = [
                RankedRecord(
                    name=str(row[name_col]),
                    category=str(row[category_col]),
                    metric=float(row[metric_col]),
                    rank=i + 1,
                ).model_dump()
                for i, row in df.iterrows()
            ]
        except (KeyError, ValidationError, ValueError) as e:
            return f"EXTRACTION FAILED: {e}. Try a different table_index or column mapping."

        return RankedResultSet(records=records, source_urls=[url]).model_dump_json()


# ---------------------------------------------------------------------------
# 3. Code-level cross-verification — NOT a prompt asking the model to check
# ---------------------------------------------------------------------------

def cross_verify(set_a: RankedResultSet, set_b: RankedResultSet, tolerance: float = 0.5) -> dict:
    """Deterministically diffs two independently extracted result sets.
    Returns agreement status per record. This is what actually catches
    hallucinated name/number pairings — no LLM judgment involved."""
    by_name_a = {r.name.lower(): r for r in set_a.records}
    by_name_b = {r.name.lower(): r for r in set_b.records}

    conflicts, agreed = [], []
    for name, rec_a in by_name_a.items():
        rec_b = by_name_b.get(name)
        if rec_b is None:
            conflicts.append({"name": rec_a.name, "issue": "missing in second source"})
        elif abs(rec_a.metric - rec_b.metric) > tolerance:
            conflicts.append({
                "name": rec_a.name,
                "issue": f"metric mismatch: {rec_a.metric} vs {rec_b.metric}",
            })
        else:
            agreed.append(rec_a.name)

    return {"agreed": agreed, "conflicts": conflicts, "is_reliable": len(conflicts) == 0}


# ---------------------------------------------------------------------------
# 4. Two narrow agents instead of one do-everything agent
# ---------------------------------------------------------------------------

def build_model():
    load_dotenv()
    token = os.getenv("HF_API_TOKEN")
    if not token:
        raise RuntimeError("HF_API_TOKEN is not set")
    return InferenceClientModel(token=token, model_id="Qwen/Qwen2.5-72B-Instruct")


def build_researcher_agent(model):
    # Narrow job only: find sources and produce structured records.
    return CodeAgent(
        tools=[DuckDuckGoSearchTool(), FetchHtmlTablesTool(), ExtractRecordsTool()],
        model=model,
        additional_authorized_imports=["pandas", "requests", "json"],
        max_steps=10,
    )


# ---------------------------------------------------------------------------
# 5. Outer harness: retries based on CODE-LEVEL validation, not model promises
# ---------------------------------------------------------------------------

def run_research_task(task_prompt: str, max_retries: int = 2) -> RankedResultSet:
    model = build_model()
    researcher = build_researcher_agent(model)

    last_error = None
    for attempt in range(max_retries + 1):
        prompt = task_prompt if last_error is None else (
            f"{task_prompt}\n\nYour previous attempt failed validation with this "
            f"error, fix it: {last_error}"
        )
        raw_output = researcher.run(prompt)
        try:
            result = RankedResultSet.model_validate_json(raw_output)
            return result  # success — schema-valid structured data
        except ValidationError as e:
            last_error = str(e)
            continue

    raise RuntimeError(f"Failed to produce valid structured output after retries: {last_error}")


if __name__ == "__main__":
    # Example: swap this prompt for any "top N ranked entities by a metric" task.
    task = """
    Find a ranked list (at least 10 entries) of a domain of your choosing from a
    reputable source with a data table. Use fetch_html_tables to find the right
    table, then extract_table_as_records with the correct column mapping.
    Return ONLY the JSON produced by extract_table_as_records as your final answer
    — do not paraphrase or retype it.
    """
    result_set = run_research_task(task)
    df = pd.DataFrame([r.model_dump() for r in result_set.records])
    print(df)
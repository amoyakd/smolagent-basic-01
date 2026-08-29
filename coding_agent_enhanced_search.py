import os
from dotenv import load_dotenv

from smolagents import CodeAgent, InferenceClientModel, DuckDuckGoSearchTool, VisitWebpageTool, Tool
import requests
import pandas as pd

model_provider = 'huggingface'  # 'local' or 'huggingface'
model = None

if model_provider == 'local':
    from smolagents import OpenAIServerModel
    model = OpenAIServerModel(
        model_id="local-model",
        api_base="http://127.0.0.1:1234/v1",
        api_key="not-needed",
        max_tokens=4096,          # was 1026 — too small for research/parsing steps
        temperature=0.2,
        extra_body={"enable_thinking": False},
    )
else:
    load_dotenv()
    hugging_face_api_token = os.getenv("HF_API_TOKEN")
    if not hugging_face_api_token:
        raise RuntimeError("HF_API_TOKEN is not set in the environment or .env file")

    model = InferenceClientModel(
        token=hugging_face_api_token,
        # Prefer a strong general-reasoning model over a code-only model for
        # research/verification tasks. Swap if you don't have quota for this one.
        model_id="Qwen/Qwen2.5-72B-Instruct",
    )


class FetchHtmlTablesTool(Tool):
    """Fetches a URL's raw HTML and parses <table> elements with pandas.read_html,
    instead of converting to markdown first. This preserves column alignment
    (e.g. player names next to their stats) that markdown conversion often
    breaks on JS-heavy stats sites like ESPNCricinfo."""

    name = "fetch_html_tables"
    description = (
        "Given a URL, downloads the raw HTML with a browser-like User-Agent and "
        "parses all <table> elements into pandas DataFrames using pd.read_html. "
        "Returns a text summary of each table's shape and first few rows so you "
        "can decide which table index to use. Use this instead of visit_webpage "
        "whenever the page contains a data table (stats, records, rankings)."
    )
    inputs = {
        "url": {
            "type": "string",
            "description": "The URL of the page containing the table(s) to extract.",
        }
    }
    output_type = "string"

    def forward(self, url: str) -> str:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        try:
            tables = pd.read_html(resp.text)
        except ValueError:
            return f"No <table> elements found at {url}. Consider using visit_webpage instead."

        summary_parts = []
        for i, df in enumerate(tables):
            summary_parts.append(
                f"--- Table {i} (shape={df.shape}) ---\n{df.head(15).to_string()}"
            )
        return "\n\n".join(summary_parts)


agent = CodeAgent(
    tools=[
        DuckDuckGoSearchTool(),      # bug fix: this was imported but never passed in before
        VisitWebpageTool(),
        FetchHtmlTablesTool(),
    ],
    model=model,
    add_base_tools=True,
    additional_authorized_imports=["markdownify", "requests", "pandas"],  # pandas was missing
    max_steps=25,
)

if __name__ == "__main__":
    agent.run(
        """
        Find the top 10 men cricketers with the highest batting averages in One Day
        Internationals (ODIs) till date (August 2026). Provide their names, countries,
        and batting averages.

        Process to follow:
        1. Use web search to find the ESPNcricinfo "Highest career batting average" ODI
           records page (or the direct Statsguru URL for it).
        2. Use fetch_html_tables (NOT visit_webpage) on that URL, since it's a data
           table and visit_webpage's markdown conversion tends to drop the player-name
           column on this specific site.
        3. Independently find a SECOND reputable source (e.g. Howstat, or a cricket
           stats aggregator site) listing the same top-10 and cross-check every player
           name against its exact numeric stats (matches, runs, highest score, average)
           to confirm the name-to-number pairing is correct. Do not trust a table where
           the name column looks empty or misaligned — treat that as a parsing failure
           and re-fetch or switch sources.
        4. Apply the standard qualification threshold used by ESPNcricinfo (minimum 20
           innings) so short, unqualified spells aren't mixed in incorrectly.
        5. Only after cross-verifying at least two sources, build a pandas DataFrame
           with columns: 'Player Name', 'Country', 'Batting Average', sorted descending
           by average, and print it.
        """
    )
from setuptools import setup, find_packages

setup(
    name="smolagents-lmstudio-examples",
    version="0.1.0",
    description="Examples of using smolagents with local LLMs via LM Studio",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(),
    install_requires=[
        "smolagents",
        "requests",
    ],
    extras_require={
        "openai": ["smolagents[openai]"],
    },
    python_requires=">=3.8",
) 
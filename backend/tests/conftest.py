"""Shared test setup: runs before any test module is imported."""

import os

# Tests use fake LLMs; don't send their traces to LangSmith. (load_dotenv never
# overrides a variable that is already set, so .env can't turn this back on.)
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

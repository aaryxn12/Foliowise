"""Which LLM the agent talks to, chosen by the FOLIOWISE_LLM setting.

Every LangChain chat model has the same methods (invoke, bind_tools, ...), so
the rest of the agent calls chat_model() and never knows which provider it got.
    FOLIOWISE_LLM=groq       free tier while building (the default)
    FOLIOWISE_LLM=anthropic  Claude Haiku for the live site
API keys come from the repo's .env locally (GROQ_API_KEY, ANTHROPIC_API_KEY), and from
SSM Parameter Store on AWS (see load_groq_key_from_ssm), never from code.
"""

import os
from functools import cache

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv()  # read .env (searching up from here) into os.environ, if found

MODELS = {
    "groq": "openai/gpt-oss-120b",
    "anthropic": "claude-haiku-5-5",
}
DEFAULT_PROVIDER = "groq"
TEMPERATURE = 0  # the same message should be routed the same way every time
# gpt-oss "thinks" before answering, billed as output tokens. The agent routes and
# explains numbers the planner already computed, so little thinking is needed.
GROQ_REASONING_EFFORT = "low"
# On AWS, the name of the SSM parameter holding the Groq key (set by the CDK stack).
GROQ_KEY_PARAMETER = "GROQ_API_KEY_PARAMETER"


@cache
def load_groq_key_from_ssm() -> None:
    """On AWS, copy the Groq key from SSM Parameter Store into the environment, once.

    Locally GROQ_API_KEY already comes from .env, so nothing is fetched. The key is
    read at runtime, never baked into the image. .strip() guards against a trailing
    newline in the stored value (it broke the Financial Document Agent's auth header).
    """
    if os.environ.get("GROQ_API_KEY") or GROQ_KEY_PARAMETER not in os.environ:
        return
    import boto3  # only needed on AWS

    response = boto3.client("ssm").get_parameter(
        Name=os.environ[GROQ_KEY_PARAMETER], WithDecryption=True
    )
    os.environ["GROQ_API_KEY"] = response["Parameter"]["Value"].strip()


def chat_model(provider: str | None = None) -> BaseChatModel:
    """The chat model for `provider`, or for the FOLIOWISE_LLM setting if not given."""
    provider = provider or os.environ.get("FOLIOWISE_LLM", DEFAULT_PROVIDER)
    if provider == "groq":
        from langchain_groq import ChatGroq

        load_groq_key_from_ssm()

        return ChatGroq(
            model=MODELS["groq"],
            temperature=TEMPERATURE,
            reasoning_effort=GROQ_REASONING_EFFORT,
        )
    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as error:  # only installed for the live site (milestone 9)
            raise ImportError(
                "Run `pip install langchain-anthropic` to use Claude"
            ) from error
        return ChatAnthropic(model=MODELS["anthropic"], temperature=TEMPERATURE)
    raise ValueError(f"Unknown FOLIOWISE_LLM {provider!r}; use one of {sorted(MODELS)}")

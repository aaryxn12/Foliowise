"""A scripted stand-in for the LLM, so agent and API tests never call Groq."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class ScriptedChatModel(GenericFakeChatModel):
    """Replies with the given messages, in order, whatever it is asked."""

    def bind_tools(self, tools, **kwargs):
        """The real model learns the tools' schemas here; the script doesn't need them."""
        return self


def scripted(*replies: AIMessage) -> ScriptedChatModel:
    """A fake LLM that gives `replies` one per call."""
    return ScriptedChatModel(messages=iter(replies))


def tool_call(name: str, **args) -> AIMessage:
    """An LLM reply that calls one tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}])

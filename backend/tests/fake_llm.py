"""A scripted stand-in for the LLM, so agent and API tests never call Groq."""

import json
import re

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk


class ScriptedChatModel(GenericFakeChatModel):
    """Replies with the given messages, in order, whatever it is asked.

    When streamed, a text reply arrives word by word (like a real LLM) and a tool
    call arrives as one chunk.
    """

    def bind_tools(self, tools, **kwargs):
        """The real model learns the tools' schemas here; the script doesn't need them."""
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = next(self.messages)
        if reply.tool_calls:
            chunks = [
                AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": call["name"],
                            "args": json.dumps(call["args"]),
                            "id": call["id"],
                            "index": index,
                        }
                        for index, call in enumerate(reply.tool_calls)
                    ],
                )
            ]
        else:
            chunks = [
                AIMessageChunk(content=piece)
                for piece in re.split(r"(\s+)", reply.content)
                if piece
            ]
        for chunk in chunks:
            if run_manager:
                run_manager.on_llm_new_token(
                    chunk.content, chunk=ChatGenerationChunk(message=chunk)
                )
            yield ChatGenerationChunk(message=chunk)


def scripted(*replies: AIMessage) -> ScriptedChatModel:
    """A fake LLM that gives `replies` one per call."""
    return ScriptedChatModel(messages=iter(replies))


def tool_call(name: str, **args) -> AIMessage:
    """An LLM reply that calls one tool."""
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}]
    )

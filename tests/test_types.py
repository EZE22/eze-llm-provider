"""Tests for the data types every provider takes in and returns."""

import pytest
from pydantic import ValidationError

from eze_llm_provider.types import ChatResult, EmbedResult, Message, ToolCall, ToolDefinition


def test_message_accepts_known_roles() -> None:
    """A message can be from the system, the user, the assistant or a tool.

    Protects the four roles every chat provider understands, so builds can
    send a full conversation, including tool results, in one list.
    """
    for role in ("system", "user", "assistant", "tool"):
        assert Message(role=role, content="hi").role == role


def test_message_rejects_unknown_role() -> None:
    """A typo in a role must fail here, not deep inside a provider.

    Protects builds from sending "assitant" and getting a confusing
    provider error, or worse, a silently ignored message.
    """
    # mypy already flags this typo before the code runs. The ignore lets
    # the test prove Pydantic also catches it at runtime, for callers
    # that build messages from data mypy never sees (JSON, config files).
    with pytest.raises(ValidationError):
        Message(role="assitant", content="hi")  # type: ignore[arg-type]


def test_tool_definition_holds_a_json_schema() -> None:
    """A tool is described by a name, a description and a JSON schema.

    Protects the shape the Lore agent will use to offer its search tool.
    """
    tool = ToolDefinition(
        name="search_creatures",
        description="Find past creatures similar to a phrase.",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
    )

    assert tool.parameters["type"] == "object"


def test_tool_call_arguments_must_be_a_dict() -> None:
    """Tool call arguments must arrive as a dict, never as a raw string.

    Protects builds from trusting model output: the adapter must parse and
    check the arguments before a build ever sees them.
    """
    with pytest.raises(ValidationError):
        ToolCall(id="call_1", name="search_creatures", arguments="{'query': 'fire'}")  # type: ignore[arg-type]


def test_chat_result_with_text_is_valid() -> None:
    """A normal reply carries text plus usage: model, tokens and latency.

    Protects the numbers each build needs for its run metrics.
    """
    result = ChatResult(
        text="A lizard that glows.",
        model="qwen3:14b",
        input_tokens=12,
        output_tokens=6,
        latency_ms=850.0,
    )

    assert result.text == "A lizard that glows."
    assert result.tool_calls == []


def test_chat_result_with_only_tool_calls_is_valid() -> None:
    """An agent turn may return tool calls and no text at all.

    Protects the Lore agent's loop, where the model asks for a search
    instead of answering.
    """
    call = ToolCall(id="call_1", name="search_creatures", arguments={"query": "fire"})
    result = ChatResult(
        tool_calls=[call], model="qwen3:14b", input_tokens=20, output_tokens=8, latency_ms=900.0
    )

    assert result.text is None
    assert result.tool_calls == [call]


def test_chat_result_must_have_text_or_tool_calls() -> None:
    """A reply with neither text nor tool calls is not a real reply.

    Protects builds from treating an empty model answer as success.
    """
    with pytest.raises(ValidationError):
        ChatResult(model="qwen3:14b", input_tokens=5, output_tokens=0, latency_ms=100.0)


@pytest.mark.parametrize(
    "field",
    ["input_tokens", "output_tokens", "latency_ms"],
)
def test_chat_result_rejects_negative_usage(field: str) -> None:
    """Token counts and latency can never be negative.

    Protects run metrics and cost estimates from impossible numbers.
    """
    usage: dict[str, float] = {"input_tokens": 1, "output_tokens": 1, "latency_ms": 1.0}
    usage[field] = -1

    with pytest.raises(ValidationError):
        ChatResult(text="ok", model="qwen3:14b", **usage)  # type: ignore[arg-type]


def test_embed_result_holds_one_vector_per_text() -> None:
    """An embedding result carries vectors plus usage.

    Protects the vector store, which expects a list of number lists.
    """
    result = EmbedResult(
        vectors=[[0.1, 0.2], [0.3, 0.4]],
        model="nomic-embed-text",
        input_tokens=4,
        latency_ms=40.0,
    )

    assert len(result.vectors) == 2


def test_embed_result_rejects_negative_usage() -> None:
    """Embedding usage follows the same no-negative-numbers rule.

    Protects metrics for the vector store's embedding calls.
    """
    with pytest.raises(ValidationError):
        EmbedResult(vectors=[[0.1]], model="nomic-embed-text", input_tokens=-1, latency_ms=1.0)

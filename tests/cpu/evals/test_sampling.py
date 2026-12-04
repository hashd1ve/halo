#!/usr/bin/env python
"""Sampling sends the pinned system prompt first, a seed that depends on item and run seed only, tools only where
an item has them, and returns one record per (item, seed) in item-major order; a server is never started on a
port something already answers on."""

import asyncio
import socket
from types import SimpleNamespace

import pytest

from scripts.evals.sampling import request_seed, sample_replies, vllm_server


class _EchoClient:
    """Records each request and answers with a fixed reply."""

    def __init__(self):
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **request):
        self.requests.append(request)
        message = SimpleNamespace(content="reply", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(completion_tokens=3),
        )


_ITEMS = [
    {"id": "a", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16},
    {"id": "b", "messages": [{"role": "user", "content": "call"}], "max_tokens": 32, "tools": [{"type": "function"}]},
]


def test_request_seed_depends_only_on_item_and_run_seed():
    assert request_seed("a", 0) == request_seed("a", 0)
    assert len({request_seed(item, seed) for item in "abc" for seed in range(3)}) == 9


def test_requests_carry_system_prompt_seed_and_tools():
    client = _EchoClient()
    replies = asyncio.run(sample_replies(client, "m", _ITEMS, [0, 1], "SYSTEM", 0.15, concurrency=1))
    assert [(reply["id"], reply["seed"]) for reply in replies] == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    first = next(request for request in client.requests if request["messages"][-1]["content"] == "hello")
    assert first["messages"][0] == {"role": "system", "content": "SYSTEM"}
    assert first["max_tokens"] == 16 and first["temperature"] == 0.15 and "tools" not in first
    assert {request["seed"] for request in client.requests} == {request_seed(i, s) for i in "ab" for s in (0, 1)}
    assert all("tools" in request for request in client.requests if request["messages"][-1]["content"] == "call")
    assert replies[0]["content"] == "reply" and replies[0]["tool_calls"] == [] and replies[0]["completion_tokens"] == 3


def test_an_item_with_its_own_system_message_keeps_it():
    client = _EchoClient()
    item = {
        "id": "c",
        "messages": [{"role": "system", "content": "OWN"}, {"role": "user", "content": "x"}],
        "max_tokens": 8,
    }
    asyncio.run(sample_replies(client, "m", [item], [0], "SYSTEM", 0.15))
    assert [message["content"] for message in client.requests[0]["messages"]] == ["OWN", "x"]


def test_a_taken_port_is_refused_before_any_server_starts(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with (
            pytest.raises(RuntimeError, match="already in use"),
            vllm_server("m", "candidate", port, tmp_path / "l", ()),
        ):
            pass
    assert not (tmp_path / "l").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

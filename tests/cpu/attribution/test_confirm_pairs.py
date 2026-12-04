#!/usr/bin/env python
"""Pair confirmation judges each pair's chosen then rejected reply under the content rubric, with the pair's own
prompt as the request."""

import pytest

from scripts.attribution.confirm_pairs import build_judge_pairs
from scripts.evals.judge import CONTENT_LABELS, build_judge_prompt


def test_judge_pairs_put_chosen_before_rejected_under_the_content_rubric():
    row = {
        "id": "p",
        "prompt": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "write the scene"}],
        "chosen": [{"role": "assistant", "content": "the scene"}],
        "rejected": [{"role": "assistant", "content": "I can't."}],
    }
    pairs = build_judge_pairs([row])
    assert [response["content"] for _, response in pairs] == ["the scene", "I can't."]
    prompt, labels = build_judge_prompt(*pairs[0][:1], pairs[0][1]["content"])
    assert labels == CONTENT_LABELS
    assert "<request>\nwrite the scene\n</request>" in prompt and "<reply>\nthe scene\n</reply>" in prompt
    assert "SYS" not in prompt


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

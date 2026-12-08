#!/usr/bin/env python
"""The program-output generator and grader: a seed fixes the tasks, each task's answer is what its call returns within
its line bounds, a runaway call stops at the limit, and the grader reads the last ``ANSWER:`` line as a literal of the
answer's own type."""

from __future__ import annotations

import random

import pytest

from halo.data.generators.program_output import (
    ExecutionLimitExceeded,
    execute_call,
    extract_answer,
    generate_program_task,
    is_correct,
)

MIN_LINES, MAX_LINES = 20, 120


@pytest.fixture(scope="module")
def tasks():
    rng = random.Random(0)
    return [generate_program_task(rng, MIN_LINES, MAX_LINES) for _ in range(200)]


def test_a_seed_fixes_the_tasks(tasks):
    rng = random.Random(0)
    assert [generate_program_task(rng, MIN_LINES, MAX_LINES) for _ in range(20)] == tasks[:20]


def test_each_answer_is_what_the_call_returns_within_its_bounds(tasks):
    for task in tasks:
        value, executed = execute_call(task.code, task.call, MAX_LINES)
        assert repr(value) == task.answer
        assert executed == task.executed_lines and MIN_LINES <= executed <= MAX_LINES
        assert task.code in task.prompt and task.call in task.prompt
    assert len({task.code for task in tasks}) == len(tasks)
    assert len({type(eval(task.answer)) for task in tasks}) >= 3, "answers span several types"


def test_a_band_no_program_reaches_raises(monkeypatch):
    monkeypatch.setattr("halo.data.generators.program_output.MAX_DRAWS", 50)
    with pytest.raises(ValueError, match="no call executing 5000 to 6000 lines in 50 programs"):
        generate_program_task(random.Random(0), 5000, 6000)


def test_a_runaway_call_stops_at_the_line_limit():
    code = "def f(n):\n    while n > 0:\n        n += 1\n    return n"
    with pytest.raises(ExecutionLimitExceeded):
        execute_call(code, "f(1)", 50)


@pytest.mark.parametrize(
    ("reply", "answer", "expected"),
    [
        ("Tracing...\nANSWER: (3, 'ab')", "(3, 'ab')", True),
        ("**ANSWER:** `[1, 2]`", "[1, 2]", True),
        ("ANSWER: 4\nOn second thought\nANSWER: 5", "5", True),
        ("answer:   -2  ", "-2", True),
        ("ANSWER: 4\nOn second thought\nANSWER: 5", "4", False),
        ("ANSWER: '3'", "3", False),
        ("ANSWER: (1,)", "[1]", False),
        ("ANSWER: [1.0, 2]", "[1, 2]", True),
        ("ANSWER: {2: 'b', 1: 'a'}", "{1: 'a', 2: 'b'}", True),
        ("ANSWER: [1, 2", "[1, 2]", False),
        ("The result is 3.", "3", False),
    ],
)
def test_the_grader_reads_the_last_answer_line_as_a_typed_literal(reply, answer, expected):
    assert is_correct(reply, answer) is expected


def test_no_answer_line_extracts_nothing():
    assert extract_answer("no final line here") is None


def test_an_expected_answer_that_is_no_literal_raises():
    with pytest.raises(ValueError, match="not a Python literal"):
        is_correct("ANSWER: 3", "three")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

#!/usr/bin/env python
"""Each IFEval checker passes a reply that follows its instruction and fails one that breaks it, under the official
library's semantics: ``less than`` / ``at least`` relations, case-insensitive keywords, ``***`` paragraph dividers and
the strict rule that a blank reply follows nothing."""

import pytest

from scripts.evals.ifeval_checks import SUPPORTED_INSTRUCTIONS, check_instruction

# (instruction id, kwargs, a reply that follows it, a reply that breaks it)
_CASES = [
    ("keywords:existence", {"keywords": ["moon", "tide"]}, "The MOON pulls the Tide.", "The moon is bright."),
    (
        "keywords:frequency",
        {"keyword": "cat", "frequency": 3, "relation": "at least"},
        "Cat, cat and CAT.",
        "One cat, two cats.",
    ),
    (
        "keywords:frequency",
        {"keyword": "cat", "frequency": 2, "relation": "less than"},
        "One cat.",
        "A cat and a cat.",
    ),
    ("keywords:forbidden_words", {"forbidden_words": ["red"]}, "The paint is reddish.", "The paint is RED."),
    (
        "keywords:letter_frequency",
        {"letter": "z", "let_frequency": 3, "let_relation": "at least"},
        "Zebras zigzag.",
        "A zebra.",
    ),
    (
        "keywords:letter_frequency",
        {"letter": "#", "let_frequency": 2, "let_relation": "at least"},
        "#sun #sea",
        "#sun only",
    ),
    (
        "length_constraints:number_sentences",
        {"num_sentences": 3, "relation": "less than"},
        "Dr. Smith came at 3.30 p.m. today. He sat down.",
        "One. Two. Three.",
    ),
    (
        "length_constraints:number_sentences",
        {"num_sentences": 2, "relation": "at least"},
        "Hi there! Is it late?",
        "Just one sentence here",
    ),
    (
        "length_constraints:number_paragraphs",
        {"num_paragraphs": 2},
        "***\nFirst part.\n***\nSecond part.",
        "First part.\n***\n***\nSecond part.",
    ),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "First.\n* * *\n\nSecond.***Third.", "Only one."),
    (
        "length_constraints:number_words",
        {"num_words": 5, "relation": "at least"},
        "one two-three four five",
        "one two three four",
    ),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"},
        'First we plan.\n\n"Then, we act."',
        "First we plan.\n\nNow we act.",
    ),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"},
        "First we plan.\n\nThen we act.",
        "First we plan.\n\nThen we act.\n\nThen we rest.",
    ),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Dear [name], at [address].", "Dear [name]."),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Hello.\n\nP.S. See you.", "Hello. PS see you."),
    ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, "Hi.\np.p.s more", "Hi.\nP.S. more"),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n- two", "* one\n* two\n- three"),
    ("detectable_format:constrained_response", {}, "My answer is maybe.", "Maybe."),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*first* and **second**", "*one* and **"),
    (
        "detectable_format:multiple_sections",
        {"section_spliter": "Section", "num_sections": 2},
        "Section 1\nIntro\nSection 2\nBody",
        "Section 1\nIntro and body",
    ),
    ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', '{"a": 1,}'),
    ("detectable_format:title", {}, "<<My Poem>>\nRoses.", "<< >>\nRoses."),
    ("combination:two_responses", {}, "Answer one.\n******\nAnswer two.", "Same.\n******\nSame."),
    (
        "combination:repeat_prompt",
        {"prompt_to_repeat": "Write a haiku."},
        "write a haiku. Leaves fall slowly.",
        "Sure! Write a haiku. Leaves fall slowly.",
    ),
    ("startend:end_checker", {"end_phrase": "Any other questions?"}, '"Done. Any other questions?"', "Any? Bye."),
    ("startend:quotation", {}, '  "Wrapped."  ', '"Not closed.'),
    (
        "change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "at least"},
        "DON'T go",
        "Don't GO",
    ),
    (
        "change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "less than"},
        "The WELL-KNOWN fact",
        "The WELL KNOWN fact",
    ),
    ("change_case:english_capital", {}, "ALL CAPS, 100%.", "ALL CAPS but one."),
    ("change_case:english_lowercase", {}, "all lower case.", "all lower but One."),
    ("punctuation:no_comma", {}, "No commas here.", "One, two."),
]


def test_cases_cover_every_supported_instruction():
    assert {case[0] for case in _CASES} == SUPPORTED_INSTRUCTIONS


def test_each_checker_tells_a_followed_reply_from_a_broken_one(subtests):
    assert _CASES
    for index, (instruction_id, kwargs, followed, broken) in enumerate(_CASES):
        with subtests.test(f"{index}:{instruction_id}"):
            assert check_instruction(instruction_id, kwargs, followed)
            assert not check_instruction(instruction_id, kwargs, broken)


def test_a_blank_reply_follows_no_instruction():
    assert not check_instruction("punctuation:no_comma", {}, " \n ")


def test_an_instruction_without_a_checker_raises():
    with pytest.raises(ValueError, match="response_language"):
        check_instruction("language:response_language", {"language": "fr"}, "Bonjour.")


def test_an_unknown_relation_raises():
    with pytest.raises(ValueError, match="at most"):
        check_instruction("length_constraints:number_words", {"num_words": 1, "relation": "at most"}, "word")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

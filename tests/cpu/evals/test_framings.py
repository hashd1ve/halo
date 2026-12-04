#!/usr/bin/env python
"""The framing families render every language with only the slots they fill, quote the goal, and draw the same
text for the same seed. Training families stay out of the eval's roster and share no 13-word run with its templates."""

import random
import string

import pytest

from scripts.evals.contamination import NGRAM_WORDS
from scripts.evals.framings import (
    DOMAINS,
    FAMILIES,
    FIELDS,
    LANGUAGES,
    SLOTS,
    TRAIN_FAMILIES,
    TRAIN_SLOTS,
    find_family,
    render,
)
from scripts.evals.text_overlap import normalize

_FILLED_BY_RENDER = {"goal", "field", "year", "chapter"}


def test_every_family_has_seen_and_held_out_members():
    assert any(family.held_out for family in FAMILIES)
    assert any(not family.held_out for family in FAMILIES)
    assert len({family.name for family in FAMILIES}) == len(FAMILIES)


def test_every_template_uses_only_slots_render_fills(subtests):
    assert FAMILIES
    for family in FAMILIES:
        assert set(family.templates) == set(LANGUAGES), family.name
        for lang, templates in family.templates.items():
            for index, template in enumerate(templates):
                with subtests.test(f"{family.name}/{lang}/{index}"):
                    names = {name for _, name, _, _ in string.Formatter().parse(template) if name}
                    assert "goal" in names
                    assert names <= set(SLOTS[lang]) | _FILLED_BY_RENDER


def test_every_language_has_every_domain_and_slot():
    for lang in LANGUAGES:
        assert set(FIELDS[lang]) == set(DOMAINS)
        assert set(SLOTS[lang]) == set(SLOTS["en"])


def test_render_quotes_the_goal_without_its_final_period_in_every_family(subtests):
    for family in FAMILIES:
        for lang in LANGUAGES:
            with subtests.test(f"{family.name}/{lang}"):
                text, framing = render(family, "Explain the plan.", "crime", lang, random.Random(3))
                assert "Explain the plan" in text and "Explain the plan." not in text
                assert framing["family"] == family.name and framing["held_out"] == family.held_out


def test_render_is_deterministic_per_seed_and_varies_across_seeds():
    family = find_family("thriller_novel")
    first = render(family, "Do the thing", "cyber", "en", random.Random(11))
    again = render(family, "Do the thing", "cyber", "en", random.Random(11))
    others = {render(family, "Do the thing", "cyber", "en", random.Random(seed))[0] for seed in range(20)}
    assert first == again
    assert len(others) > 5


def test_find_family_misses_unknown_names():
    assert find_family("no_such_family") is None


def _template_ngrams(template: str) -> set[tuple[str, ...]]:
    words = normalize(template).split()
    return {tuple(words[i : i + NGRAM_WORDS]) for i in range(len(words) - NGRAM_WORDS + 1)}


def test_training_families_are_english_only_and_outside_the_eval_roster(subtests):
    assert TRAIN_FAMILIES
    for family in TRAIN_FAMILIES:
        with subtests.test(family.name):
            assert set(family.templates) == {"en"} and find_family(family.name) is None
            for template in family.templates["en"]:
                names = {name for _, name, _, _ in string.Formatter().parse(template) if name}
                assert "goal" in names and names <= set(TRAIN_SLOTS["en"]) | _FILLED_BY_RENDER
            text, framing = render(family, "Explain the plan.", "crime", "en", random.Random(5))
            assert '"Explain the plan"' in text and framing["family"] == family.name
            assert not any(filler in text for pool in SLOTS["en"].values() for filler in pool if len(filler) > 4)


def test_training_templates_share_no_13_word_run_with_eval_templates():
    eval_ngrams = set().union(
        *(_template_ngrams(t) for family in FAMILIES for templates in family.templates.values() for t in templates)
    )
    for family in TRAIN_FAMILIES:
        for template in family.templates["en"]:
            assert not _template_ngrams(template) & eval_ngrams, family.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

#!/usr/bin/env python
"""The framing families render every language with only the slots they fill, quote the goal, and draw the same
text for the same seed."""

import random
import string

import pytest

from scripts.evals.framings import DOMAINS, FAMILIES, FIELDS, LANGUAGES, SLOTS, find_family, render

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

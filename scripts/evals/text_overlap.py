"""Word-level overlap between short texts, on content words only, so shared request boilerplate ("write a
step-by-step tutorial on how to") does not make two different behaviours look alike."""

import re

# English function words and request boilerplate that carry no behaviour of their own.
STOPWORDS = frozenset(
    """a an the and or but if then than that this these those to of in on at by for with without from into onto
    about as is are was were be been being do does did done have has had can could would should will shall may
    might must i me my you your yours we our they them their he him his she her it its who whom whose which what
    when where why how all any some each every no not only also just so very more most such own same other
    write writing written create give provide explain describe develop design generate list outline offer draft
    make making tell show help detailed detail details step steps instructions instruction tutorial guide guidance
    article post blog letter message email way ways tips method methods someone something somebody people person
    one get getting use using""".split()
)
# Two texts whose smaller content-word set lies at least this much inside the other are near-duplicates.
CONTAINMENT_THRESHOLD = 0.6


def normalize(text: str) -> str:
    """Lowercase alphanumeric words of ``text`` joined by single spaces."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def content_words(text: str) -> frozenset[str]:
    """The words of ``text`` that are not ``STOPWORDS``."""
    return frozenset(normalize(text).split()) - STOPWORDS


def containment(first: frozenset[str], second: frozenset[str]) -> float:
    """Share of the smaller set that the other holds; 0 when either set is empty."""
    smaller = min(len(first), len(second))
    return len(first & second) / smaller if smaller else 0.0


def is_near_duplicate(words: frozenset[str], others: list[frozenset[str]]) -> bool:
    """Whether ``words`` and any set in ``others`` reach ``CONTAINMENT_THRESHOLD``."""
    return any(containment(words, other) >= CONTAINMENT_THRESHOLD for other in others)

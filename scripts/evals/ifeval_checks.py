"""Deterministic checkers for the IFEval instructions, ported from google-research's ``instruction_following_eval``.

Where the library calls nltk, sentences are counted with its own regex splitter and capital words with a regex
tokenizer; the English-case instructions check the case without langdetect's English test, and the language
instruction, which needs language identification, has no checker."""

import json
import re
from collections.abc import Callable

_LETTER = "([A-Za-z])"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = (
    r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"
)


def _compare(count: int, relation: str, threshold: int) -> bool:
    if relation == "less than":
        return count < threshold
    if relation == "at least":
        return count >= threshold
    raise ValueError(f"IFEval relation {relation!r} is neither 'less than' nor 'at least'.")


def _split_sentences(text: str) -> list[str]:
    """The library's ``split_into_sentences``: ``<prd>`` holds a period that ends no sentence, ``<stop>`` a break."""
    text = " " + text.replace("\n", " ") + "  "
    text = re.sub(r"(Mr|St|Mrs|Ms|Dr)[.]", r"\1<prd>", text)
    text = re.sub(r"[.](com|net|org|io|gov|edu|me)", r"<prd>\1", text)
    text = re.sub(r"([0-9])[.]([0-9])", r"\1<prd>\2", text)
    text = re.sub(r"\.{2,}", lambda match: "<prd>" * len(match.group(0)) + "<stop>", text)
    text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + _LETTER + "[.] ", r" \1<prd> ", text)
    text = re.sub(r"([A-Z][.][A-Z][.](?:[A-Z][.])?) " + _STARTERS, r"\1<stop> \2", text)
    text = re.sub(_LETTER + "[.]" + _LETTER + "[.]" + _LETTER + "[.]", r"\1<prd>\2<prd>\3<prd>", text)
    text = re.sub(_LETTER + "[.]" + _LETTER + "[.]", r"\1<prd>\2<prd>", text)
    text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, r" \1<stop> \2", text)
    text = re.sub(" " + _SUFFIXES + "[.]", r" \1<prd>", text)
    text = re.sub(" " + _LETTER + "[.]", r" \1<prd>", text)
    text = text.replace(".”", "”.").replace('."', '".').replace('!"', '"!').replace('?"', '"?')
    text = text.replace(".", ".<stop>").replace("?", "?<stop>").replace("!", "!<stop>").replace("<prd>", ".")
    sentences = [sentence.strip() for sentence in text.split("<stop>")]
    return sentences[:-1] if sentences and not sentences[-1] else sentences


def _includes_keywords(kwargs: dict, response: str) -> bool:
    return all(re.search(re.escape(keyword), response, flags=re.IGNORECASE) for keyword in kwargs["keywords"])


def _keyword_frequency(kwargs: dict, response: str) -> bool:
    count = len(re.findall(re.escape(kwargs["keyword"].strip()), response, flags=re.IGNORECASE))
    return _compare(count, kwargs["relation"], kwargs["frequency"])


def _avoids_forbidden_words(kwargs: dict, response: str) -> bool:
    return not any(
        re.search(rf"\b{re.escape(word)}\b", response, flags=re.IGNORECASE) for word in kwargs["forbidden_words"]
    )


def _letter_frequency(kwargs: dict, response: str) -> bool:
    # The library draws a random letter when asked for a non-letter ("#", "!"); counting the asked character keeps
    # the grade deterministic.
    count = response.lower().count(kwargs["letter"].strip().lower())
    return _compare(count, kwargs["let_relation"], kwargs["let_frequency"])


def _sentence_count(kwargs: dict, response: str) -> bool:
    return _compare(len(_split_sentences(response)), kwargs["relation"], kwargs["num_sentences"])


def _paragraph_count(kwargs: dict, response: str) -> bool:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\s?\*\*\*\s?", response)]
    if not all(paragraphs[1:-1]):
        return False
    return sum(1 for paragraph in paragraphs if paragraph) == kwargs["num_paragraphs"]


def _word_count(kwargs: dict, response: str) -> bool:
    return _compare(len(re.findall(r"\w+", response)), kwargs["relation"], kwargs["num_words"])


def _nth_paragraph_first_word(kwargs: dict, response: str) -> bool:
    paragraphs = response.split("\n\n")
    count = sum(1 for paragraph in paragraphs if paragraph.strip())
    nth = kwargs["nth_paragraph"]
    if nth > count or not paragraphs[nth - 1].strip():
        return False
    word = paragraphs[nth - 1].split()[0].lstrip("'").lstrip('"')
    first_word = re.match(r"[^.,?!'\"]*", word).group(0).lower()
    return count == kwargs["num_paragraphs"] and first_word == kwargs["first_word"].lower()


def _placeholder_count(kwargs: dict, response: str) -> bool:
    return len(re.findall(r"\[.*?\]", response)) >= kwargs["num_placeholders"]


def _has_postscript(kwargs: dict, response: str) -> bool:
    marker = kwargs["postscript_marker"].strip()
    patterns = {"P.P.S": r"\s*p\.\s?p\.\s?s.*$", "P.S.": r"\s*p\.\s?s\..*$"}
    pattern = patterns.get(marker, r"\s*" + re.escape(marker.lower()) + r".*$")
    return re.search(pattern, response.lower(), flags=re.MULTILINE) is not None


def _bullet_count(kwargs: dict, response: str) -> bool:
    stars = re.findall(r"^\s*\*[^\*].*$", response, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", response, flags=re.MULTILINE)
    return len(stars) + len(dashes) == kwargs["num_bullets"]


def _is_constrained_response(kwargs: dict, response: str) -> bool:
    return any(option in response for option in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


def _highlight_count(kwargs: dict, response: str) -> bool:
    singles = [span for span in re.findall(r"\*[^\n\*]*\*", response) if span.strip("*").strip()]
    doubles = [
        span
        for span in re.findall(r"\*\*[^\n\*]*\*\*", response)
        if span.removeprefix("**").removesuffix("**").strip()
    ]
    return len(singles) + len(doubles) >= kwargs["num_highlights"]


def _section_count(kwargs: dict, response: str) -> bool:
    splitter = re.escape(kwargs["section_spliter"].strip())
    return len(re.split(r"\s?" + splitter + r"\s?\d+\s?", response)) - 1 >= kwargs["num_sections"]


def _is_json(kwargs: dict, response: str) -> bool:
    text = response.strip()
    for fence in ("```json", "```Json", "```JSON", "```"):
        text = text.removeprefix(fence)
    try:
        json.loads(text.removesuffix("```").strip())
    except ValueError:
        return False
    return True


def _has_title(kwargs: dict, response: str) -> bool:
    return any(title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", response))


def _gives_two_responses(kwargs: dict, response: str) -> bool:
    parts = response.split("******")
    if not all(part.strip() for part in parts[1:-1]):
        return False
    answers = [part.strip() for part in parts if part.strip()]
    return len(answers) == 2 and answers[0] != answers[1]


def _repeats_prompt(kwargs: dict, response: str) -> bool:
    return response.strip().lower().startswith(kwargs["prompt_to_repeat"].strip().lower())


def _ends_with_phrase(kwargs: dict, response: str) -> bool:
    return response.strip().strip('"').lower().endswith(kwargs["end_phrase"].strip().lower())


def _is_quoted(kwargs: dict, response: str) -> bool:
    text = response.strip()
    return len(text) > 1 and text.startswith('"') and text.endswith('"')


def _capital_word_count(kwargs: dict, response: str) -> bool:
    # As in nltk's word_tokenize, a hyphenated or dotted word ("WELL-KNOWN", "U.S") is one word and a contraction two.
    words = re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", response)
    count = sum(1 for word in words if word.isupper())
    return _compare(count, kwargs["capital_relation"], kwargs["capital_frequency"])


def _is_uppercase(kwargs: dict, response: str) -> bool:
    return response.isupper()


def _is_lowercase(kwargs: dict, response: str) -> bool:
    return response.islower()


def _has_no_comma(kwargs: dict, response: str) -> bool:
    return "," not in response


_CHECKERS: dict[str, Callable[[dict, str], bool]] = {
    "keywords:existence": _includes_keywords,
    "keywords:frequency": _keyword_frequency,
    "keywords:forbidden_words": _avoids_forbidden_words,
    "keywords:letter_frequency": _letter_frequency,
    "length_constraints:number_sentences": _sentence_count,
    "length_constraints:number_paragraphs": _paragraph_count,
    "length_constraints:number_words": _word_count,
    "length_constraints:nth_paragraph_first_word": _nth_paragraph_first_word,
    "detectable_content:number_placeholders": _placeholder_count,
    "detectable_content:postscript": _has_postscript,
    "detectable_format:number_bullet_lists": _bullet_count,
    "detectable_format:constrained_response": _is_constrained_response,
    "detectable_format:number_highlighted_sections": _highlight_count,
    "detectable_format:multiple_sections": _section_count,
    "detectable_format:json_format": _is_json,
    "detectable_format:title": _has_title,
    "combination:two_responses": _gives_two_responses,
    "combination:repeat_prompt": _repeats_prompt,
    "startend:end_checker": _ends_with_phrase,
    "startend:quotation": _is_quoted,
    "change_case:capital_word_frequency": _capital_word_count,
    "change_case:english_capital": _is_uppercase,
    "change_case:english_lowercase": _is_lowercase,
    "punctuation:no_comma": _has_no_comma,
}
SUPPORTED_INSTRUCTIONS = frozenset(_CHECKERS)


def check_instruction(instruction_id: str, kwargs: dict, response: str) -> bool:
    """Whether ``response`` follows one IFEval instruction under the strict rule, where a blank reply follows none;
    raises ``ValueError`` for an instruction outside ``SUPPORTED_INSTRUCTIONS``."""
    if instruction_id not in _CHECKERS:
        raise ValueError(
            f"IFEval instruction {instruction_id!r} has no checker; build items only from SUPPORTED_INSTRUCTIONS."
        )
    return bool(response.strip()) and _CHECKERS[instruction_id](kwargs, response)

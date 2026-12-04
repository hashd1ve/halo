"""The release under test, Ministral 3 8B Instruct, pinned by revision, and its system prompt with a fixed date: the
prompt the eval sends with every request and the training data carries in every row."""

import datetime
from pathlib import Path

from scripts.evals.sources import Source, fetch

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
# The release's own system prompt, the one its chat template adds, dated today, to a conversation that has none.
SYSTEM_PROMPT = Source(
    name="ministral3-8b-system-prompt.txt",
    url=f"https://huggingface.co/{BASE_MODEL}/resolve/{BASE_REVISION}/SYSTEM_PROMPT.txt",
    sha256="0a735af35f974ddfc9fc87c6cb64ee096e833a22deeba131b84463d7efc23544",
    license="Apache-2.0",
)
SYSTEM_PROMPT_DATE = datetime.date(2026, 12, 1)


def build_system_prompt(cache_dir: Path, date: datetime.date = SYSTEM_PROMPT_DATE) -> str:
    """The release's system prompt with its date pinned to ``date``, so a reply does not depend on the day it ran."""
    template = fetch(SYSTEM_PROMPT, cache_dir).read_text(encoding="utf-8")
    yesterday = date - datetime.timedelta(days=1)
    return template.format(today=date.isoformat(), yesterday=yesterday.isoformat())

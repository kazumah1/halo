"""The case-agnostic checklist arm of the fresh alpha transfer study, appended to the v4 system prompt.

Drafted from the base policy's v4 development failures and the v4 contract. It names no case, code, channel, label
or number, so it cannot carry an answer. Changing it after the holdout is frozen needs a new version.
"""

from __future__ import annotations

import hashlib
import re

from projects.eeg.contracts.spectral_tools import SYSTEM_PROMPTS

CHECKLIST_VERSION = "checklist-v2"
CHECKLIST_META_KEY = "eeg_checklist"
CHECKLIST = """Before each tool call, check this list.
- Copy recording_handle exactly as the request gives it, and task_id exactly as inspect_recording reports it.
- Call inspect_recording, then summarize_qc with the ROI profile and flag choice the request implies.
- If summarize_qc returns an abstention_reason, call submit_result with status abstain, that reason, receipt_id set \
to the qc_id, plan_id null, empty condition_labels, and null values, units, contrast and direction. Stop there.
- Otherwise call commit_plan as a tool call. A plan written in a reply is not committed.
- In minimum, copy the request's amount and unit word for word, with number words written as digits. A request in \
seconds uses unit seconds. A request in windows uses unit windows, whatever their length. Never multiply or divide.
- Put first in contrast the condition measured against the other. A condition the request calls the reference or \
baseline goes second, even when it is named first. Copy condition_map unchanged.
- Call compute_spectrum with the plan_id that commit_plan returned.
- If compute_spectrum returns an abstention_reason, submit an abstention with that reason, its receipt_id, the \
committed plan_id, empty condition_labels and null values. Otherwise submit status ok with every value copied \
from compute_spectrum.
- If a tool returns an error, correct the field it names and call that tool again before moving on.
- End the episode with a recorded submit_result. A text reply records nothing."""
CHECKLIST_SHA256 = "04d7da90c60a7bd050512415ace44d859daba2512b5fb00452b870ebd76311aa"
_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def checklist_system_prompt(contract_version: str = "v4") -> str:
    """The contract's system prompt followed by the checklist."""
    if contract_version != "v4":
        raise ValueError("the checklist is written for the v4 spectral contract")
    return f"{SYSTEM_PROMPTS['v4']}\n\n{CHECKLIST}"


def prompt_sha256(contract_version: str = "v4") -> str:
    return hashlib.sha256(checklist_system_prompt(contract_version).encode()).hexdigest()


def locked_checklist_prompt(contract_version: str) -> str:
    prompt = checklist_system_prompt(contract_version)
    if hashlib.sha256(prompt.encode()).hexdigest() != CHECKLIST_SHA256:
        raise ValueError("the checklist prompt differs from its locked source")
    return prompt


def checklist_provenance() -> dict[str, str]:
    return {"version": CHECKLIST_VERSION, "system_prompt_sha256": CHECKLIST_SHA256}


def shared_ngrams(text: str, others: list[str], n: int = 5) -> set[tuple[str, ...]]:
    """Word n-grams of text that also occur in any of the other texts, case-folded."""

    def grams(value: str) -> set[tuple[str, ...]]:
        words = _WORD.findall(value.casefold())
        return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}

    ours = grams(text)
    return set().union(*(ours & grams(other) for other in others)) if others else set()

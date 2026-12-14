"""The locked checklist prompt stays fixed and case-agnostic."""

import ast
import gzip
import json
import re
from pathlib import Path

import pytest

from projects.eeg.contracts.spectral_tools import SYSTEM_PROMPTS
from projects.eeg.evaluation.checklist import (
    CHECKLIST,
    CHECKLIST_SHA256,
    checklist_system_prompt,
    prompt_sha256,
    shared_ngrams,
)

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "agent-docs/eeg/development/runs"
GENERATOR = ROOT / "projects/eeg/generation/cases.py"


def _development_goals() -> list[str]:
    # All distinct public goals across the five released development panels.
    goals = json.loads((RUNS / "requests.json").read_bytes())
    assert len(set(goals)) == 128
    # Also check any earlier development trajectories present locally.
    for path in sorted(RUNS.glob("**/*trajectories.jsonl.gz")):
        for line in gzip.decompress(path.read_bytes()).decode().splitlines():
            row = json.loads(line)
            if row.get("type") == "episode":
                goals.append(row["messages"][1]["content"].split("\nRecording handle:")[0])
    return goals


def _generator_phrasing() -> list[str]:
    tree = ast.parse(GENERATOR.read_text())
    return [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]


def test_the_checklist_prompt_is_locked():
    assert prompt_sha256() == CHECKLIST_SHA256
    assert checklist_system_prompt().startswith(SYSTEM_PROMPTS["v4"] + "\n\n")
    with pytest.raises(ValueError, match="v4"):
        checklist_system_prompt("v3")


def test_the_checklist_names_no_number_identifier_or_case_value():
    assert not re.search(r"\d", CHECKLIST)
    assert not re.search(r"\b(?:t|mp|rec)-[0-9a-f]{6,}|[0-9a-f]{16,}", CHECKLIST)
    for value in ("eyes", "posterior", "occipital", "O1", "O2", "P3", "P4", "Cz"):
        assert value not in CHECKLIST


def test_the_checklist_shares_no_phrasing_with_development_goals():
    goals = _development_goals()
    assert len(goals) >= 88
    assert shared_ngrams(CHECKLIST, goals, n=4) == set()


def test_shared_ngrams_finds_copied_wording():
    goal = "Each condition needs at least ten clean windows."
    assert shared_ngrams("Remember: needs at least ten clean data.", [goal], n=4) == {
        ("needs", "at", "least", "ten"),
        ("at", "least", "ten", "clean"),
    }
    assert shared_ngrams("unrelated words entirely here", [goal]) == set()


def test_the_checklist_shares_no_phrasing_with_the_goal_generator():
    phrasing = _generator_phrasing()
    assert any("as the reference" in text for text in phrasing)
    assert shared_ngrams(CHECKLIST, phrasing, n=4) == set()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

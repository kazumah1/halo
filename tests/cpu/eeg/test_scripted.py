import pytest

from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import AnalysisPlan, VerifierSpec
from projects.eeg.environment.episode import SpectralEpisode
from projects.eeg.fixtures.spectral import build_spectral_fixture
from projects.eeg.halo.scripted import run_scripted


@pytest.mark.parametrize(
    ("goal", "minimum", "apply_flags", "direction"),
    [
        ("Compare eyes-open relative to eyes-closed posterior alpha power.", 10, True, "second_higher"),
        (
            "Using occipital sensors, compare eyes-closed relative to eyes-open alpha power. "
            "Require 40 clean seconds per condition. Treat annotations as advisory only.",
            20,
            False,
            None,
        ),
    ],
)
def test_scripted_controller_uses_public_goal(tmp_path, goal, minimum, apply_flags, direction):
    build_spectral_fixture(tmp_path)
    case = load_public_case(tmp_path, "alpha_forward").model_copy(update={"goal": goal})
    result = run_scripted(SpectralEpisode(tmp_path, case))
    first = "eyes_open" if direction is not None else "eyes_closed"
    second = "eyes_closed" if direction is not None else "eyes_open"
    plan = AnalysisPlan(
        protocol_id="alpha_welch_v0",
        roi_profile="posterior4" if direction else "occipital2",
        contrast=[first, second],
        condition_map=case.condition_map,
        minimum_count=minimum,
        apply_supplied_flags=apply_flags,
    )
    verifier = VerifierSpec(
        task_id=case.task_id,
        input_digest=case.input_digest,
        registry_version=case.registry_version,
        required_plan=plan,
    )
    assert result.submission.direction == direction
    assert result.submission.abstention_reason == (None if direction else "insufficient_clean_windows")
    assert result.tool_attempts == 5
    assert result.episode.grade(verifier).success


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

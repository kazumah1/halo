"""A fresh cohort is scored without sealed inputs, and never in place of the sealed cohort."""

import json
from argparse import Namespace

import pytest

from projects.eeg.halo.node_score import RELEASE_PROTOCOL, verify_fresh_cohort

SEALED_FREEZE = json.loads(RELEASE_PROTOCOL.read_bytes())["cohort_freeze_sha256"]


def _args(**sealed):
    return Namespace(
        **{"protocol": None, "protocol_sha256": None, "isolation_receipt": None, "training_inputs": None} | sealed
    )


def test_admits_a_new_cohort_without_sealed_inputs():
    assert verify_fresh_cohort(_args(), {"freeze_sha256": "0" * 64}) == {"fresh_cohort": True}


def test_refuses_the_sealed_cohort():
    with pytest.raises(ValueError, match="only under its locked protocol"):
        verify_fresh_cohort(_args(), {"freeze_sha256": SEALED_FREEZE})


@pytest.mark.parametrize("field", ["protocol", "protocol_sha256", "isolation_receipt", "training_inputs"])
def test_refuses_sealed_inputs(field):
    with pytest.raises(ValueError, match="takes no sealed scoring inputs"):
        verify_fresh_cohort(_args(**{field: "x"}), {"freeze_sha256": "0" * 64})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

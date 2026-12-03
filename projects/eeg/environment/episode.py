"""State and receipts for EEG tool episodes."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from projects.eeg.contracts.erp_tools import ERP_CONTRACT_VERSION, ERP_RECEIPT_GUIDANCE, EEGContractVersion
from projects.eeg.contracts.loading import load_signal
from projects.eeg.contracts.records import (
    AnalysisPlan,
    Direction,
    Evidence,
    Grade,
    PublicCase,
    Submission,
    VerifierSpec,
)
from projects.eeg.contracts.spectral_tools import (
    MINIMUM_COUNT_GUIDANCE,
    MINIMUM_REQUEST_GUIDANCE,
    SUBMISSION_REASON_GUIDANCE,
    SUBMISSION_RECEIPT_GUIDANCE,
    SpectralContractVersion,
    parse_tool_plan,
)
from projects.eeg.environment.analysis import inspect_alpha_qc, inspect_erp_qc, measure_alpha, measure_erp
from projects.eeg.grading.replay import flags_match_for_grading, grade_submission

_REGISTRY = Path(__file__).parents[1] / "contracts" / "protocols.json"


@dataclass(frozen=True)
class QCReceipt:
    roi_profile: str
    apply_flags: bool
    evidence: Evidence


class _EEGEpisode:
    def __init__(self, root: Path, case: PublicCase, contract_version: EEGContractVersion):
        if case.family != self.family:
            raise ValueError(f"only {self.family} is supported")
        self.root = root
        self.case = case
        self.contract_version = contract_version
        self.protocol = json.loads(_REGISTRY.read_bytes())[self.protocol_id]
        self.plan = None
        self.plan_id = None
        self.submission = None
        self._qc = {}
        self._plan_qc = None
        self._measurements = {}

    def inspect_recording(self, recording_handle: str):
        self._require_recording(recording_handle)
        return self.case.model_dump(mode="json")

    def summarize_qc(self, recording_handle: str, roi_profile: str, apply_supplied_flags: bool):
        self._require_recording(recording_handle)
        if self.plan is not None:
            raise ValueError("analysis plan is already committed")
        profiles = self.protocol["roi_profiles"]
        if roi_profile not in profiles:
            raise ValueError(f"unsupported {self.profile_name} ROI profile")
        channels, minimum = profiles[roi_profile]
        eligible, excluded, reason = self._inspect_qc(
            self.case, load_signal(self.root, self.case), channels, minimum, apply_supplied_flags
        )
        qc_id = uuid4().hex
        evidence = Evidence(
            task_id=self.case.task_id,
            input_digest=self.case.input_digest,
            plan_id=None,
            receipt_id=qc_id,
            eligible_channels=eligible,
            excluded_channels=excluded,
            conditions={},
            abstention_reason=reason,
        )
        self._qc[qc_id] = QCReceipt(roi_profile, apply_supplied_flags, evidence)
        return {
            "qc_id": qc_id,
            "eligible_channels": eligible,
            "excluded_channels": excluded,
            "abstention_reason": reason,
        }

    def commit_plan(self, recording_handle: str, qc_id: str, plan: AnalysisPlan):
        self._require_recording(recording_handle)
        if self.plan is not None:
            raise ValueError("analysis plan is already committed")
        qc = self._qc.get(qc_id)
        if qc is None or (qc.roi_profile, qc.apply_flags) != (plan.roi_profile, plan.apply_supplied_flags):
            raise ValueError("QC receipt does not match the plan")
        if qc.evidence.abstention_reason is not None:
            raise ValueError("QC prerequisites failed; submit a supported abstention with the QC receipt")
        minimum_counts = self.protocol["minimum_counts"]
        checks = (
            (plan.protocol_id == self.protocol_id, f"protocol_id must be {self.protocol_id}."),
            (set(plan.contrast) == set(self.labels), f"contrast must include {self.labels[0]} and {self.labels[1]}."),
            (plan.minimum_count in minimum_counts, self._minimum_error()),
            (plan.condition_map == self.case.condition_map, "condition_map must match inspect_recording exactly."),
        )
        failures = [message for valid, message in checks if not valid]
        if failures:
            if self.contract_version != "v0":
                raise ValueError(" ".join(failures))
            raise ValueError("plan is incompatible with the public protocol or recording metadata")
        self.plan = plan.model_copy(deep=True)
        self.plan_id = uuid4().hex
        self._plan_qc = qc.evidence
        return {"plan_id": self.plan_id}

    def _measure(self, plan_id: str):
        if self.plan is None or plan_id != self.plan_id:
            raise ValueError("unknown or uncommitted plan")
        evidence = self._plan_qc
        conditions, values, reason = self._measure_signal(
            self.case, self.plan, load_signal(self.root, self.case), evidence.eligible_channels, self.protocol
        )
        receipt_id = uuid4().hex
        self._measurements[receipt_id] = evidence.model_copy(
            update={
                "plan_id": plan_id,
                "receipt_id": receipt_id,
                "conditions": conditions,
                "abstention_reason": reason,
            }
        )
        return {
            "receipt_id": receipt_id,
            "condition_values": values or None,
            "condition_unit": self.condition_unit if values else None,
            "candidate_counts": {label: len(e.candidate_ids) for label, e in conditions.items()},
            "accepted_counts": {label: len(e.accepted_ids) for label, e in conditions.items()},
            "abstention_reason": reason,
        }

    def _append_contrast(self, result):
        contrast, unit = None, None
        direction: Direction | None = None
        if result["abstention_reason"] is None:
            first, second = self.plan.contrast
            values = result["condition_values"]
            contrast = self._contrast(values[first], values[second])
            unit = self.contrast_unit
            direction = (
                "first_higher" if contrast > 0.1 else "second_higher" if contrast < -0.1 else "within_resolution"
            )
        result.update(contrast_value=contrast, contrast_unit=unit, direction=direction)

    def submit_result(self, submission: Submission | dict):
        if not isinstance(submission, Submission):
            try:
                submission = Submission.model_validate(submission)
            except ValidationError as error:
                if self.contract_version not in {"v3", "v4", ERP_CONTRACT_VERSION}:
                    raise
                fields = sorted(
                    {
                        item["loc"][0]
                        for item in error.errors()
                        if item["loc"] and item["loc"][0] in Submission.model_fields
                    }
                )
                problems = ", ".join(fields) if fields else "submission object"
                raise ValueError(
                    f"Result unrecorded. Fix {problems} in submit_result and try again. "
                    f"{SUBMISSION_REASON_GUIDANCE} {self.receipt_guidance}"
                ) from None
        if self.submission is not None:
            raise ValueError("a submission is already recorded")
        if submission.task_id != self.case.task_id or submission.plan_id != self.plan_id:
            raise ValueError("submission belongs to another task or plan")
        if self.plan is None:
            qc = self._qc.get(submission.receipt_id)
            valid_receipt = qc is not None and qc.evidence.abstention_reason is not None
        else:
            valid_receipt = submission.receipt_id in self._measurements
        if not valid_receipt:
            if self.contract_version in {"v3", "v4", ERP_CONTRACT_VERSION}:
                raise ValueError(f"Unknown or inapplicable receipt. {self.receipt_guidance}")
            raise ValueError("unknown or inapplicable receipt")
        self.submission = submission.model_copy(deep=True)
        return {"recorded": True}

    def grade(self, verifier: VerifierSpec) -> Grade:
        evidence = None
        if self.submission is not None:
            receipt_id = self.submission.receipt_id
            if self.plan is None:
                qc = self._qc[receipt_id]
                required = verifier.required_plan
                flags_match = flags_match_for_grading(
                    self.case, qc.apply_flags, required.apply_supplied_flags, self.contract_version
                )
                if qc.roi_profile != required.roi_profile or not flags_match:
                    return Grade(success=False, reward=0, reason="incorrect_qc_profile")
                evidence = qc.evidence
            else:
                evidence = self._measurements[receipt_id]
        return grade_submission(
            self.root,
            self.case,
            verifier,
            self.plan,
            self.submission,
            evidence,
            contract_version=self.contract_version,
        )

    def _require_recording(self, handle: str):
        if handle != self.case.recording_handle:
            raise ValueError("unknown recording handle")


class SpectralEpisode(_EEGEpisode):
    family = "alpha_compare"
    protocol_id = "alpha_welch_v0"
    profile_name = "spectral"
    labels = ("eyes_open", "eyes_closed")
    condition_unit = "uV2"
    contrast_unit = "dB"
    receipt_guidance = SUBMISSION_RECEIPT_GUIDANCE
    _inspect_qc = staticmethod(inspect_alpha_qc)
    _measure_signal = staticmethod(measure_alpha)

    def __init__(self, root: Path, case: PublicCase, *, contract_version: SpectralContractVersion = "v0"):
        super().__init__(root, case, contract_version)

    def _minimum_error(self):
        counts = self.protocol["minimum_counts"]
        if self.contract_version == "v3":
            return f"minimum_count must be one of {counts}. {MINIMUM_COUNT_GUIDANCE}"
        if self.contract_version == "v4":
            return (
                f"The requested minimum must resolve to one of {counts} clean two-second windows "
                f"per condition. {MINIMUM_REQUEST_GUIDANCE}"
            )
        return f"minimum_count must be one of {counts}."

    @staticmethod
    def _contrast(first, second):
        return 10.0 * math.log10(first / second)

    def commit_tool_plan(self, recording_handle: str, qc_id: str, plan: object):
        normalized = parse_tool_plan(plan, self.contract_version)
        result = self.commit_plan(recording_handle, qc_id, normalized)
        if self.contract_version == "v4":
            result["minimum_count"] = normalized.minimum_count
        return result

    def compute_spectrum(self, plan_id: str):
        result = self._measure(plan_id)
        if self.contract_version in {"v2", "v3", "v4"}:
            self._append_contrast(result)
        return result


class ERPEpisode(_EEGEpisode):
    family = "erp_mean_contrast"
    protocol_id = "erp_mean_v0"
    profile_name = "ERP"
    labels = ("target", "standard")
    condition_unit = "uV"
    contrast_unit = "uV"
    receipt_guidance = ERP_RECEIPT_GUIDANCE
    _inspect_qc = staticmethod(inspect_erp_qc)
    _measure_signal = staticmethod(measure_erp)

    def __init__(self, root: Path, case: PublicCase):
        super().__init__(root, case, ERP_CONTRACT_VERSION)

    def _minimum_error(self):
        counts = self.protocol["minimum_counts"]
        return f"minimum_count must be one of {counts} accepted trials per condition."

    @staticmethod
    def _contrast(first, second):
        return first - second

    def commit_tool_plan(self, recording_handle: str, qc_id: str, plan: object):
        return self.commit_plan(recording_handle, qc_id, AnalysisPlan.model_validate(plan))

    def compute_erp(self, plan_id: str):
        result = self._measure(plan_id)
        self._append_contrast(result)
        result["condition_labels"] = list(self.plan.contrast)
        return result

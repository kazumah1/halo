"""Torch-free native tool contract for the event-related potential protocol."""

from dataclasses import replace
from typing import Literal

from pydantic import Field

from projects.eeg.contracts.records import AnalysisPlan
from projects.eeg.contracts.spectral_tools import (
    SPECTRAL_TOOLS,
    SUBMISSION_REASON_GUIDANCE,
    SYSTEM_PROMPTS,
    SpectralContractVersion,
)

ERP_CONTRACT_VERSION = "erp-v0"
EEGContractVersion = SpectralContractVersion | Literal["erp-v0"]
ERP_RECEIPT_GUIDANCE = (
    "Copy receipt_id from this episode's compute_erp output, or use qc_id for an abstention from summarize_qc."
)
ERP_SYSTEM_PROMPT = (
    "Use the EEG tools to report the requested event-related potential contrast. Inspect public recording metadata, "
    "assess the requested ROI, and commit a plan before calling compute_erp. The supported protocol is erp_mean_v0. "
    "Use centroparietal3 (CPz, Pz, POz; at least two eligible channels) or parietal1 (Pz). The defaults are "
    "centroparietal3, target followed by standard, twenty accepted trials per condition, and applying supplied flags. "
    "Follow any different ROI, condition order, trial minimum or flags in the request. In commit_plan, set "
    "minimum_count to the requested accepted trial count per condition, either 20 or 30. Copy the observed code "
    "to label condition_map from inspect_recording. "
    "Call submit_result even if the result is an abstention. For an ok result, copy condition_labels, values, units, "
    "contrast and direction from compute_erp. For an abstention, use empty condition_labels and null values, units, "
    "contrast and direction. Use null plan_id only when the QC tool established the abstention before commit_plan. "
    + SUBMISSION_REASON_GUIDANCE
    + " "
    + ERP_RECEIPT_GUIDANCE
)
EEG_SYSTEM_PROMPTS = {**SYSTEM_PROMPTS, ERP_CONTRACT_VERSION: ERP_SYSTEM_PROMPT}


class _ERPPlanRequest(AnalysisPlan):
    protocol_id: Literal["erp_mean_v0"]
    roi_profile: Literal["centroparietal3", "parietal1"]
    minimum_count: Literal[20, 30] = Field(description="Accepted trials required per condition.")
    condition_map: dict[str, str] = Field(description="Event code to label. Copy unchanged from inspect_recording.")


_inspect, _qc, _commit, _compute, _submit = SPECTRAL_TOOLS
ERP_TOOLS = (
    _inspect,
    _qc,
    replace(_commit, nested=("plan", _ERPPlanRequest)),
    replace(
        _compute,
        name="compute_erp",
        description="Measure ERP means, signed microvolt contrast, and direction under the committed plan.",
    ),
    _submit,
)


def erp_input_schema(tool):
    schema = tool.input_schema()
    if tool.name == "submit_result":
        fields = schema["properties"]["submission"]["properties"]
        fields["abstention_reason"]["description"] = SUBMISSION_REASON_GUIDANCE
        fields["receipt_id"]["description"] = ERP_RECEIPT_GUIDANCE
    return schema

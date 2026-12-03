"""Torch-free spectral policy prompt, tool schemas, and episode budgets."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from projects.eeg.contracts.records import AnalysisPlan, SpectralMinimum, SpectralPlanRequest, Submission

SpectralContractVersion = Literal["v0", "v1", "v2", "v3", "v4"]
TOOL_LIMIT = 8
TURN_LIMIT = 10
TOKEN_LIMIT = 4096
EVAL_TURN_TOKEN_LIMIT = 1024
USER_TEMPLATE = "{goal}\nRecording handle: {recording_handle}"
SYSTEM_PROMPT = (
    "Use the EEG tools to answer the user's analysis request. Inspect the recording, assess the requested ROI's "
    "quality, and commit the protocol before computing power. The spectral protocol alpha_welch_v0 supports "
    "posterior4 (O1, O2, P3, P4; minimum three) and occipital2 (O1, O2; minimum two). Use posterior4 and "
    "ten clean windows per condition unless the user specifies otherwise. Forty clean seconds requires twenty "
    "windows. Apply supplied quality flags unless instructed otherwise. Use only the observed mapping and "
    "the requested condition order. Report condition power in uV2 and first-versus-second contrast as "
    "10 log10(first power / second power) in dB. Direction thresholds are strictly above +0.1 dB or strictly "
    "below -0.1 dB, otherwise within_resolution. Submit one structured result with the measurement receipt. "
    "If the tools establish a scientific prerequisite failure, submit an abstention using its reason and receipt."
)
_PLAN_SETUP = (
    "Use the EEG tools to answer the user's analysis request. Inspect the recording, assess the requested ROI's "
    "quality, and commit the protocol before computing power. The spectral protocol alpha_welch_v0 supports "
    "posterior4 (O1, O2, P3, P4; needs at least three eligible channels) and occipital2 (O1, O2; needs both "
    "channels). Use posterior4 and ten clean windows per condition unless the user specifies otherwise. "
)
_PLAN_MAPPING = (
    "Apply supplied quality flags unless instructed otherwise. Copy the event code to "
    "condition label mapping from inspect_recording and use the requested condition order. "
)
_PLAN_INSTRUCTIONS = (
    _PLAN_SETUP
    + "The plan's minimum_count counts clean two-second windows (500 samples each). A request for N clean seconds "
    "means N/2 windows. " + _PLAN_MAPPING
)
MINIMUM_COUNT_GUIDANCE = (
    "minimum_count counts clean two-second windows per condition. Divide seconds by 2. "
    "20 clean seconds means 10 windows. 40 clean seconds means 20 windows. "
    "If the goal specifies windows, copy the window count as written, including '20 clean 2-second windows'."
)
MINIMUM_REQUEST_GUIDANCE = (
    "In commit_plan, copy the requested amount and unit into minimum. "
    'For 20 clean seconds use {"amount": 20, "unit": "seconds"}. '
    'For 20 clean two-second windows use {"amount": 20, "unit": "windows"}. '
    "The tool converts a seconds request to windows."
)
SUBMISSION_REASON_GUIDANCE = (
    "Set abstention_reason to null for an ok result. For an abstention, copy the tool's reason."
)
SUBMISSION_RECEIPT_GUIDANCE = (
    "Copy receipt_id from this episode's compute_spectrum output, or use qc_id for an abstention from summarize_qc."
)
SUBMISSION_TEXT_NUDGE = (
    "Your text reply left the result unrecorded. Call submit_result for the result or abstention using the EEG tool "
    "receipt. If you still need a receipt, continue with the EEG tools."
)
_ABSTENTION_INSTRUCTIONS = (
    "If the tools establish a scientific prerequisite failure, submit an abstention using its reason and receipt."
)
_SUBMISSION_INSTRUCTIONS = (
    "Call submit_result for both an ok result and an abstention. A text reply leaves the result unrecorded. "
    "For an ok result, copy condition_values, condition_unit, contrast_value, contrast_unit, and direction "
    "from compute_spectrum and use the committed condition order. For an abstention, use empty condition_labels "
    "and null values, units, contrast, and direction. "
    + SUBMISSION_REASON_GUIDANCE
    + " "
    + SUBMISSION_RECEIPT_GUIDANCE
)
SYSTEM_PROMPTS = {
    "v0": SYSTEM_PROMPT,
    "v1": _PLAN_INSTRUCTIONS
    + (
        "Report condition power in uV2 and first-versus-second contrast as 10 log10(first power / second power) in "
        "dB. Direction thresholds are strictly above +0.1 dB or strictly below -0.1 dB, otherwise within_resolution. "
        "Submit one structured result with the measurement receipt. "
    )
    + _ABSTENTION_INSTRUCTIONS,
    "v2": _PLAN_INSTRUCTIONS
    + (
        "Copy condition_values, contrast_value, contrast_unit, and direction from compute_spectrum. Report condition "
        "power in uV2 and use the committed condition order. Submit one structured result with the measurement receipt. "
    )
    + _ABSTENTION_INSTRUCTIONS,
    "v3": _PLAN_SETUP + MINIMUM_COUNT_GUIDANCE + " " + _PLAN_MAPPING + _SUBMISSION_INSTRUCTIONS,
    "v4": _PLAN_SETUP + MINIMUM_REQUEST_GUIDANCE + " " + _PLAN_MAPPING + _SUBMISSION_INSTRUCTIONS,
}


def parse_tool_plan(plan: object, version: SpectralContractVersion) -> AnalysisPlan:
    if version == "v4":
        return SpectralPlanRequest.model_validate(plan).analysis_plan()
    return AnalysisPlan.model_validate(plan)


@dataclass(frozen=True)
class SpectralTool:
    name: str
    description: str
    fields: tuple[tuple[str, str, str], ...]
    nested: tuple[str, type[BaseModel]] | None = None
    v2_description: str | None = None

    def description_for(self, contract_version: SpectralContractVersion) -> str:
        if contract_version in {"v2", "v3", "v4"} and self.v2_description is not None:
            return self.v2_description
        return self.description

    def input_schema(self, contract_version: SpectralContractVersion = "v0") -> dict:
        properties = {name: {"type": kind, "description": meaning} for name, kind, meaning in self.fields}
        definitions = {}
        if self.nested is not None:
            key, model = self.nested
            if contract_version == "v4" and model is AnalysisPlan:
                model = SpectralPlanRequest
            nested = model.model_json_schema()
            if contract_version != "v0" and model in {AnalysisPlan, SpectralPlanRequest}:
                nested["properties"]["condition_map"]["description"] = (
                    "Maps each event code to its condition label. Copy condition_map unchanged from inspect_recording."
                )
            if contract_version == "v3" and model is AnalysisPlan:
                nested["properties"]["minimum_count"]["description"] = MINIMUM_COUNT_GUIDANCE
            if contract_version in {"v3", "v4"} and model is Submission:
                nested["properties"]["abstention_reason"]["description"] = SUBMISSION_REASON_GUIDANCE
                nested["properties"]["receipt_id"]["description"] = SUBMISSION_RECEIPT_GUIDANCE
            definitions = nested.pop("$defs", {})
            if model is SpectralPlanRequest:
                nested["properties"]["minimum"] = definitions.pop(SpectralMinimum.__name__)
            properties[key] = nested
        schema = {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
        if definitions:
            schema["$defs"] = definitions
        return schema

    def openai_schema(self, contract_version: SpectralContractVersion = "v0") -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description_for(contract_version),
                "parameters": self.input_schema(contract_version),
            },
        }


_HANDLE = ("recording_handle", "string", "Recording handle from the task.")
SPECTRAL_TOOLS = (
    SpectralTool("inspect_recording", "Read public recording metadata.", (_HANDLE,)),
    SpectralTool(
        "summarize_qc",
        "Assess the selected ROI before measurement.",
        (
            _HANDLE,
            ("roi_profile", "string", "Supported ROI profile."),
            ("apply_supplied_flags", "boolean", "Apply supplied acquisition flags."),
        ),
    ),
    SpectralTool(
        "commit_plan",
        "Commit the requested analysis plan once.",
        (_HANDLE, ("qc_id", "string", "ROI quality receipt ID."), ("plan", "object", "Analysis plan.")),
        ("plan", AnalysisPlan),
    ),
    SpectralTool(
        "compute_spectrum",
        "Measure alpha power under the committed plan.",
        (("plan_id", "string", "Committed plan ID."),),
        v2_description="Measure alpha power, signed dB contrast, and direction in the committed condition order.",
    ),
    SpectralTool(
        "submit_result",
        "Submit the structured result or supported abstention.",
        (("submission", "object", "Final result with the execution receipt."),),
        ("submission", Submission),
    ),
)

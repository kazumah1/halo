"""Versioned EEG episode records and public/trusted boundaries."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Index = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(gt=0)]
Family = Literal["alpha_compare", "erp_mean_contrast"]
Direction = Literal["first_higher", "second_higher", "within_resolution"]
Abstention = Literal[
    "insufficient_metadata",
    "insufficient_roi_channels",
    "insufficient_clean_windows",
    "insufficient_clean_trials",
    "unresolvable_band_power",
]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True, frozen=True)


class Span(Record):
    start: Index
    end: Positive

    @model_validator(mode="after")
    def validate_bounds(self):
        if self.start >= self.end:
            raise ValueError("span start must precede its end")
        return self


class ConditionSpan(Span):
    code: str


class Event(Record):
    event_id: str
    sample: Index
    code: str


class PublicCase(Record):
    schema_version: Literal["eeg_v0"]
    registry_version: Literal["eeg_v0"]
    task_id: str
    family: Family
    goal: str
    recording_handle: str
    input_digest: Digest
    shape: Annotated[list[Positive], Field(min_length=2, max_length=2)]
    sampling_rate: Literal[250]
    units: Literal["V"]
    channel_names: list[str] | None
    channel_types: list[str] | None
    reference: str | None
    condition_map: dict[str, str] | None
    bad_channels: list[str] = Field(default_factory=list)
    bad_spans: list[Span] = Field(default_factory=list)
    spans: list[ConditionSpan] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_axes(self):
        channels, samples = self.shape
        if self.channel_names is not None and (
            len(self.channel_names) != channels or len(set(self.channel_names)) != channels
        ):
            raise ValueError("channel names must match the channel axis and be unique")
        if self.channel_types is not None and len(self.channel_types) != channels:
            raise ValueError("channel types must match the channel axis")
        if any(span.end > samples for span in [*self.spans, *self.bad_spans]):
            raise ValueError("span exceeds recording length")
        if any(event.sample >= samples for event in self.events):
            raise ValueError("event lies outside recording")
        if len({event.event_id for event in self.events}) != len(self.events):
            raise ValueError("event IDs must be unique")
        ordered_spans = sorted(self.spans, key=lambda span: span.start)
        if any(left.end > right.start for left, right in zip(ordered_spans, ordered_spans[1:], strict=False)):
            raise ValueError("condition spans must not overlap")
        return self


class _AnalysisPlanFields(Record):
    protocol_id: Literal["alpha_welch_v0", "erp_mean_v0"]
    roi_profile: Literal["posterior4", "occipital2", "centroparietal3", "parietal1"]
    contrast: Annotated[list[str], Field(min_length=2, max_length=2)]
    condition_map: dict[str, str]


class AnalysisPlan(_AnalysisPlanFields):
    minimum_count: Positive
    apply_supplied_flags: bool


class SpectralMinimum(Record):
    amount: Positive = Field(description="The amount stated in the request per condition, such as 20.")
    unit: Literal["seconds", "windows"] = Field(
        description="The unit stated in the request. A two-second window is a window."
    )

    def window_count(self) -> int:
        if self.unit == "windows":
            return self.amount
        windows, remainder = divmod(self.amount, 2)
        if remainder:
            raise ValueError("A minimum in seconds must be a multiple of two for this protocol.")
        return windows


class SpectralPlanRequest(_AnalysisPlanFields):
    minimum: SpectralMinimum
    apply_supplied_flags: bool

    def analysis_plan(self) -> AnalysisPlan:
        return AnalysisPlan(**self.model_dump(exclude={"minimum"}), minimum_count=self.minimum.window_count())


class Submission(Record):
    task_id: str
    plan_id: str | None
    status: Literal["ok", "abstain"]
    condition_labels: Annotated[list[str], Field(max_length=2)]
    condition_values: dict[str, FiniteFloat] | None
    condition_unit: Literal["uV2", "uV"] | None
    contrast_value: FiniteFloat | None
    contrast_unit: Literal["dB", "uV"] | None
    direction: Direction | None
    abstention_reason: Abstention | None
    receipt_id: str


class VerifierSpec(Record):
    task_id: str
    input_digest: Digest
    registry_version: Literal["eeg_v0"]
    required_plan: AnalysisPlan


class ConditionEvidence(Record):
    candidate_ids: list[str]
    accepted_ids: list[str]
    rejected: dict[str, str]
    discarded_tail_samples: Index = 0


class Evidence(Record):
    task_id: str
    input_digest: Digest
    plan_id: str | None
    receipt_id: str
    eligible_channels: list[str]
    excluded_channels: dict[str, str]
    conditions: dict[str, ConditionEvidence]
    abstention_reason: Abstention | None = None


class Grade(Record):
    success: bool
    reward: Literal[0, 1]
    reason: str


class CaseSpec(Record):
    seed: Index
    lineage_id: str
    split: Literal["train", "development", "blind_test"]
    task_id: str
    family: Family
    plan: AnalysisPlan
    parameters: dict[str, FiniteFloat] = Field(default_factory=dict)


class CaseBundle(Record):
    public_dir: str
    verifier_ref: str
    provenance_ref: str
    input_digest: Digest
    schema_version: Literal["eeg_v0"] = "eeg_v0"

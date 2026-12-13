"""Halo native-tool adapter for spectral and ERP EEG episodes."""

import json
from pathlib import Path

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolBudgetExhausted, ToolParameter
from projects.eeg.contracts.erp_tools import (
    EEG_SYSTEM_PROMPTS,
    ERP_CONTRACT_VERSION,
    ERP_TOOLS,
    EEGContractVersion,
    erp_input_schema,
)
from projects.eeg.contracts.loading import load_public_case
from projects.eeg.contracts.records import VerifierSpec
from projects.eeg.contracts.spectral_tools import (
    SPECTRAL_TOOLS,
    SUBMISSION_TEXT_NUDGE,
    TOOL_LIMIT,
    TURN_LIMIT,
    USER_TEMPLATE,
)
from projects.eeg.environment.episode import ERPEpisode, SpectralEpisode
from projects.eeg.evaluation.checklist import locked_checklist_prompt


class EEGEnvironment(NativeToolUseEnvironment):
    """Bind each tool to the current trajectory and score verified submissions."""

    requires_answer = True
    DEFAULT_MAX_TURNS = TURN_LIMIT
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(
        self,
        public_root: str,
        *,
        contract_version: EEGContractVersion = "v0",
        checklist_control: bool = False,
        **kwargs,
    ):
        self.public_root = Path(public_root).resolve(strict=True)
        self.contract_version = contract_version
        erp = contract_version == ERP_CONTRACT_VERSION
        handlers = {
            "inspect_recording": self._inspect,
            "summarize_qc": self._qc,
            "commit_plan": self._commit,
            "compute_spectrum": self._compute,
            "compute_erp": self._compute_erp,
            "submit_result": self._submit,
        }
        registry = NativeToolRegistry()
        for tool in ERP_TOOLS if erp else SPECTRAL_TOOLS:
            registry.register(
                NativeTool(
                    tool.name,
                    tool.description if erp else tool.description_for(contract_version),
                    [ToolParameter(*field) for field in tool.fields],
                    handler=handlers[tool.name],
                    input_schema=erp_input_schema(tool) if erp else tool.input_schema(contract_version),
                )
            )
        super().__init__(
            tool_registry=registry,
            system_prompt=(
                locked_checklist_prompt(contract_version)
                if checklist_control
                else EEG_SYSTEM_PROMPTS[contract_version]
            ),
            max_tool_calls_per_turn=TOOL_LIMIT,
            **kwargs,
        )

    def _reset_single(self, prompt, context=None):
        ctx = context or {}
        task_id = ctx.get("task_id")
        if not isinstance(task_id, str):
            raise ValueError("EEG dataset rows require task_id in context_fields")
        case = load_public_case(self.public_root, task_id)
        if prompt != case.goal:
            raise ValueError("dataset prompt differs from the public case goal")
        answer = ctx.get(ANSWER_KEY)
        verifier = (
            VerifierSpec.model_validate_json(answer)
            if isinstance(answer, str)
            else VerifierSpec.model_validate(answer)
        )
        if (verifier.task_id, verifier.input_digest, verifier.registry_version) != (
            case.task_id,
            case.input_digest,
            case.registry_version,
        ):
            raise ValueError("EEG verifier identity differs from the public case")
        prompt = USER_TEMPLATE.format(goal=case.goal, recording_handle=case.recording_handle)
        trajectory = super()._reset_single(prompt, ctx)
        trajectory.info["_eeg_episode"] = (
            ERPEpisode(self.public_root, case)
            if self.contract_version == ERP_CONTRACT_VERSION
            else SpectralEpisode(self.public_root, case, contract_version=self.contract_version)
        )
        trajectory.info["_eeg_verifier"] = verifier
        trajectory.info["eeg_tool_attempts"] = 0
        if self.contract_version != "v0":
            trajectory.info["eeg_contract_version"] = self.contract_version
        return trajectory

    def _step_single(self, trajectory, action, context=None):
        result = super()._step_single(trajectory, action, context)
        if trajectory.info["_eeg_episode"].submission is not None:
            trajectory.info[COMPLETED_KEY] = True
            return result._replace(done=True)
        if trajectory.info["eeg_tool_attempts"] >= TOOL_LIMIT:
            return result._replace(done=True, truncated=True)
        return result

    def _finalize_text_response(self, trajectory, action, *, last_turn):
        if (
            self.contract_version in {"v3", "v4", ERP_CONTRACT_VERSION}
            and not last_turn
            and trajectory.num_turns < self.max_turns
            and not trajectory.info.get("eeg_submission_nudged")
        ):
            trajectory.info["eeg_submission_nudged"] = True
            trajectory.add_message(Message.user(SUBMISSION_TEXT_NUDGE))
            return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})
        return super()._finalize_text_response(trajectory, action, last_turn=last_turn)

    def _execute_tool_calls(self, tool_calls, trajectory):
        attempts = trajectory.info["eeg_tool_attempts"]
        trajectory.info["eeg_tool_attempts"] += len(tool_calls)
        results = []
        reward = 0.0
        for offset, call in enumerate(tool_calls[: self.max_tool_calls_per_turn]):
            if attempts + offset >= TOOL_LIMIT or trajectory.info["_eeg_episode"].submission is not None:
                result = self._result_from_call(call, ToolBudgetExhausted("Episode closed or tool budget spent."))
                reward += self._account_tool_result(result, trajectory)
                results.append(result)
                continue
            one, delta = super()._execute_tool_calls([call], trajectory)
            results.extend(one)
            reward += delta
        return results, reward

    def _grade_episode(self, trajectory, context=None):
        grade = trajectory.info["_eeg_episode"].grade(trajectory.info["_eeg_verifier"])
        trajectory.info["eeg_solved"] = grade.success
        trajectory.info["eeg_grade_reason"] = grade.reason
        return EpisodeGrade(float(grade.reward))

    def rollout_metrics(self, trajectory):
        return {
            **super().rollout_metrics(trajectory),
            SOLVE_RATE_KEY: float(trajectory.info.get("eeg_solved", False)),
            "episode/eeg_tool_attempts": float(trajectory.info.get("eeg_tool_attempts", 0)),
        }

    def _episode_state(self) -> SpectralEpisode | ERPEpisode:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("EEG tool call requires an active episode")
        return trajectory.info["_eeg_episode"]

    def _inspect(self, recording_handle):
        return json.dumps(self._episode_state().inspect_recording(recording_handle))

    def _qc(self, recording_handle, roi_profile, apply_supplied_flags):
        return json.dumps(self._episode_state().summarize_qc(recording_handle, roi_profile, apply_supplied_flags))

    def _commit(self, recording_handle, qc_id, plan):
        return json.dumps(self._episode_state().commit_tool_plan(recording_handle, qc_id, plan))

    def _compute(self, plan_id):
        return json.dumps(self._episode_state().compute_spectrum(plan_id))

    def _compute_erp(self, plan_id):
        return json.dumps(self._episode_state().compute_erp(plan_id))

    def _submit(self, submission):
        return json.dumps(self._episode_state().submit_result(submission))


def build_eeg_environment(config):
    """Construct the environment from the complete Halo environment configuration."""
    return EEGEnvironment(**config)


def build_erp_environment(config):
    if config.get("contract_version", ERP_CONTRACT_VERSION) != ERP_CONTRACT_VERSION:
        raise ValueError("eeg_erp requires the erp-v0 contract")
    return EEGEnvironment(**(config | {"contract_version": ERP_CONTRACT_VERSION}))


def register_eeg_environments():
    register_environment("eeg_spectral", build_eeg_environment)
    register_environment("eeg_erp", build_erp_environment)

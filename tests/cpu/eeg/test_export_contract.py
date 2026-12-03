"""Teacher contract export must work without Halo or torch."""

import json

import pytest

from projects.eeg.contracts.spectral_tools import parse_tool_plan
from projects.eeg.data.demonstrations import EpisodeContract, contract_sha256
from projects.eeg.data.export_contract import build_contract, main


def test_host_export_includes_strict_nested_schemas(tmp_path):
    contract = build_contract()
    assert contract.system_prompt
    assert (contract.tool_limit, contract.max_turns, contract.max_generated_tokens) == (8, 10, 4096)
    tools = {tool["function"]["name"]: tool["function"]["parameters"] for tool in contract.tools}
    assert set(tools) == {"inspect_recording", "summarize_qc", "commit_plan", "compute_spectrum", "submit_result"}
    assert tools["summarize_qc"]["properties"]["apply_supplied_flags"]["type"] == "boolean"
    plan = tools["commit_plan"]["properties"]["plan"]
    assert plan["additionalProperties"] is False
    assert "minimum_count" in plan["required"]

    output = tmp_path / "contract.json"
    assert main(["--output", str(output)]) == 0
    payload = json.loads(output.read_bytes())
    assert payload == contract.model_dump() | {"contract_sha256": contract_sha256(contract)}


def test_v1_export_versions_policy_without_changing_v0(tmp_path):
    v0 = build_contract()
    assert "contract_version" not in v0.model_dump()
    assert contract_sha256(v0) == "f7c690e2cad23e354db8e0e3f9dc3385c15430795a83596074b90d04db71220d"

    output = tmp_path / "v1.json"
    assert main(["--contract-version", "v1", "--output", str(output)]) == 0
    payload = json.loads(output.read_bytes())
    sha = payload.pop("contract_sha256")
    v1 = EpisodeContract.model_validate(payload)
    assert v1.contract_version == "v1"
    assert sha == contract_sha256(v1) == "29c9de2eb87924e4cf3a3b0cc52e580f2d937184971ba12f17f42afb8a1b2adb"
    assert "minimum_count counts clean two-second windows" in v1.system_prompt
    assert "at least three eligible channels" in v1.system_prompt
    plan = next(tool["function"] for tool in v1.tools if tool["function"]["name"] == "commit_plan")
    assert (
        "event code to its condition label"
        in (plan["parameters"]["properties"]["plan"]["properties"]["condition_map"]["description"])
    )


def test_v2_export_describes_derived_measurement_and_retains_v1_input_schemas():
    v1, v2 = (build_contract(version) for version in ("v1", "v2"))
    assert v2.contract_version == "v2"
    assert contract_sha256(v2) == "80369c05786ac782513a8bffb28fe6c8b7d5e1940fd9753354cfc69355ba7ea9"
    assert (
        "Copy condition_values, contrast_value, contrast_unit, and direction from compute_spectrum" in v2.system_prompt
    )
    for old, new in zip(v1.tools, v2.tools, strict=True):
        assert old["function"]["name"] == new["function"]["name"]
        assert old["function"]["parameters"] == new["function"]["parameters"]
        if new["function"]["name"] == "compute_spectrum":
            assert "contrast" in new["function"]["description"]
        else:
            assert old == new


def test_v3_export_places_units_and_submission_requirements_in_the_schema():
    contract = build_contract("v3")
    assert contract_sha256(contract) == "fe84469cdece0edcbd3bdd4820b94fbb282537a14bbd68f31acb370eb6d1163c"
    tools = {tool["function"]["name"]: tool["function"]["parameters"] for tool in contract.tools}
    minimum = tools["commit_plan"]["properties"]["plan"]["properties"]["minimum_count"]
    assert "20 clean seconds means 10 windows" in minimum["description"]
    assert "40 clean seconds means 20 windows" in minimum["description"]
    assert "copy the window count" in minimum["description"]
    submission = tools["submit_result"]["properties"]["submission"]
    assert "abstention_reason" in submission["required"]
    assert "null for an ok result" in submission["properties"]["abstention_reason"]["description"]
    assert "submit_result" in contract.system_prompt


def test_v4_commit_schema_requires_literal_amount_and_unit():
    contract = build_contract("v4")
    commit = next(
        tool["function"]["parameters"] for tool in contract.tools if tool["function"]["name"] == "commit_plan"
    )
    plan = commit["properties"]["plan"]
    assert "minimum" in plan["required"] and "minimum_count" not in plan["properties"]
    assert plan["additionalProperties"] is False
    minimum = plan["properties"]["minimum"]
    assert minimum["required"] == ["amount", "unit"]
    assert minimum["properties"]["unit"]["enum"] == ["seconds", "windows"]


@pytest.mark.parametrize(
    ("amount", "unit", "windows"), [(20, "seconds", 10), (40, "seconds", 20), (20, "windows", 20)]
)
def test_v4_plan_normalizes_an_explicit_minimum(amount, unit, windows):
    fields = {
        "protocol_id": "alpha_welch_v0",
        "roi_profile": "posterior4",
        "contrast": ["eyes_closed", "eyes_open"],
        "condition_map": {"a": "eyes_closed", "b": "eyes_open"},
        "apply_supplied_flags": True,
    }
    assert parse_tool_plan(fields | {"minimum": {"amount": amount, "unit": unit}}, "v4").model_dump() == (
        fields | {"minimum_count": windows}
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

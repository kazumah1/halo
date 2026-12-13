"""Scope protected HF proxy credentials to their intended endpoint and cohort."""

import pytest

from projects.eeg.halo.node_score import endpoint_auth

HF_ENDPOINT = "https://123abc--8000.hf.jobs/v1"


def test_hf_job_credentials_are_supplied_without_command_line_values(monkeypatch):
    monkeypatch.setenv("EEG_HF_JOB_TOKEN", "dummy-token")
    args, env = endpoint_auth(HF_ENDPOINT, protected_hf_job=True, split="development")
    assert args == []
    assert env == {"OPENAI_API_KEY": "dummy-token"}


def test_local_default_remains_token_free(monkeypatch):
    monkeypatch.setenv("EEG_HF_JOB_TOKEN", "dummy-token")
    assert endpoint_auth("http://127.0.0.1:8000/v1", protected_hf_job=False, split="blind_test") == (
        ["--api_key", "node-local"],
        {},
    )


@pytest.mark.parametrize(
    ("url", "split"),
    [
        (HF_ENDPOINT, "blind_test"),
        (HF_ENDPOINT.replace("https", "http"), "development"),
        ("https://123abc--8000.hf.jobs.example.org/v1", "development"),
        ("https://user@123abc--8000.hf.jobs/v1", "development"),
        (HF_ENDPOINT + "?redirect=https://example.org", "development"),
    ],
)
def test_token_is_rejected_outside_the_protected_development_path(monkeypatch, url, split):
    monkeypatch.setenv("EEG_HF_JOB_TOKEN", "dummy-token")
    with pytest.raises(ValueError, match="HTTPS HF Jobs"):
        endpoint_auth(url, protected_hf_job=True, split=split)


def test_missing_hf_token_fails_before_scoring(monkeypatch):
    monkeypatch.delenv("EEG_HF_JOB_TOKEN", raising=False)
    with pytest.raises(ValueError, match="Set EEG_HF_JOB_TOKEN"):
        endpoint_auth(HF_ENDPOINT, protected_hf_job=True, split="development")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

import pytest

from projects.eeg.lab import query_example, query_transfer


@pytest.mark.parametrize("mode", query_transfer.MODES)
def test_example_is_valid_and_changes_only_demonstration(mode):
    case, turns = query_example.example(mode)
    assert query_transfer.grade(mode, case, turns[1]["content"])["solve"]
    _, original = query_transfer._locked(mode)
    _, demo = query_example.requests(mode)
    assert len(demo) == 128
    for (key, body), (before, plain) in zip(demo, original, strict=True):
        assert key["request_sha256"] != before["request_sha256"]
        assert body["messages"][1:3] == turns
        assert body["messages"][::3] == plain["messages"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

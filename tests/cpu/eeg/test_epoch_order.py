"""The inventory control must exchange exactly two labels without changing any other input."""

import json

import pytest

from projects.eeg.lab import epoch_hosted, epoch_inventory, epoch_order, epoch_study, epoch_tasks, task


def test_hosted_prompts_are_exactly_the_untuned_inputs():
    jobs = epoch_hosted.requests()
    assert task.fingerprint(jobs) == epoch_study.LOCK.with_name("epoch-hosted.sha256").read_text().strip()
    base = epoch_study.locked()[2][:64]
    assert len(jobs) == 128
    for i, (_, body) in enumerate(jobs):
        assert body["messages"] == base[i % 64][1]["messages"]
        assert body["max_tokens"] == 768


def test_one_inventory_change_per_question(tmp_path):
    pairs, _, _ = epoch_study.locked()
    paths = []
    for desc in (False, True):
        jobs = epoch_inventory.requests(descending=desc)
        lock = epoch_inventory.LOCK.with_name("epoch-descending.json") if desc else epoch_inventory.LOCK
        assert task.fingerprint(jobs) == json.loads(lock.read_bytes())["requests"]
        answers = []
        for key, body in jobs:
            i, j = map(int, key["id"].split("-"))
            case = pairs[i][j]
            labels = sorted([case["first"], case["second"]], reverse=desc)
            expected = (
                epoch_tasks.prompt(case, case["question"])
                + "\nComplete list of stored condition names: "
                + task.encode(labels)
            )
            assert body["messages"][-1]["content"] == expected
            copy = case | {"first": labels[0], "second": labels[1]}
            answers.append(task.encode(key | {"finish": "stop", "text": epoch_tasks.gold(copy)}))
        path = tmp_path / str(desc)
        path.write_text("\n".join(answers))
        paths.append(path)
    for report in epoch_order.analyze(paths).values():
        assert report["aligned_to_opposed"] == {"exact to reversed": 64}
    with pytest.raises(ValueError):
        epoch_order.analyze(paths[::-1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

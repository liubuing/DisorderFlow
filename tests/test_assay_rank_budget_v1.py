import csv
import io
import json

import pytest

from scripts import assay_rank_budget_v1 as budget


@pytest.fixture
def trial(tmp_path, monkeypatch):
    lock = tmp_path / "older_lock.json"
    lock.write_text('{"status":"fixture"}')
    plan = tmp_path / "budget.json"
    plan.write_text(json.dumps({"seed": 20261201, "model_lock_sha256": budget.blind.digest(lock)}))
    monkeypatch.setattr(budget.blind, "LOCK", lock)
    monkeypatch.setattr(budget.blind, "OUT", tmp_path / "older_trial")
    monkeypatch.setattr(budget.blind, "model_lock", lambda: {"status": "fixture"})
    monkeypatch.setattr(budget, "PLAN", plan)
    monkeypatch.setattr(budget, "OUT", tmp_path)
    features = tmp_path / "features.csv"
    features.write_text("variant_id,sequence,structure\na,3,2\nb,3,4\nc,1,1\nd,4,1\ne,0,0\nf,0,2\n")

    def mock_register(cohort, batch, path):
        rows = budget.blind.records(path, ("variant_id", "sequence", "structure"))
        return {"features_sha256": budget.blind.digest(path), "model_lock_sha256": budget.blind.digest(lock),
                "predictions": {key: dict(zip(budget.blind.ARMS, (v["sequence"], v["structure"])))
                                for key, v in rows.items()}}

    monkeypatch.setattr(budget.blind, "register", mock_register)
    sources = tmp_path / "sources.csv"
    sources.write_text("variant_id,source\na,A\nb,A\nc,B\nd,B\ne,B\nf,B\n")
    return ["register", "trast_h3", "fixture", str(features), "--sources", str(sources),
            "--budget", "6", "--slots", "2", "--endpoint-id", "example-assay",
            "--unit", "score", "--min-hit", "2"]


def test_order_invariance_and_sampling(trial):
    predictions = {key: dict.fromkeys(budget.blind.ARMS, 1.0) for key in "abcdefgh"}
    sources = {key: "A" if key in "ab" else "B" for key in predictions}
    selected, codes, quotas = budget.nominate(predictions, sources, 4, 20261201, "d44")
    assert quotas == {"A": 1, "B": 3}
    assert selected[budget.blind.ARMS[0]] == selected[budget.blind.ARMS[1]]
    assert len(codes) == len(set().union(*selected.values()))
    assert len(set(codes.values())) == len(codes)
    assert (selected, codes, quotas) == budget.nominate(
        dict(reversed(predictions.items())), dict(reversed(sources.items())), 4, 20261201, "d44")


def test_budget_and_registration_are_enforced(trial):
    too_small = trial.copy()
    too_small[too_small.index("--budget") + 1] = "2"
    with pytest.raises(ValueError, match="unique samples"):
        budget.main(too_small)
    with pytest.raises(ValueError, match="source inventory"):
        budget.main([x for x in trial if x not in ("--sources", str(budget.OUT / "sources.csv"))])
    budget.main(trial)
    budget.main(trial)
    changed = trial[:-1] + ["3"]
    with pytest.raises(ValueError, match="different contents"):
        budget.main(changed)
    with pytest.raises(ValueError, match="retained digest"):
        budget.main(["sheet", "trast_h3", "--registration-sha256", "0" * 64])


def test_blind_measurement_and_incomplete_data(trial, capsys):
    budget.main(trial)
    capsys.readouterr()
    receipt = budget.OUT / "trast_h3_registration.json"
    hashed = budget.blind.digest(receipt)
    registered = budget.blind.read_json(receipt)
    budget.main(["sheet", "trast_h3", "--registration-sha256", hashed])
    sheet = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert len(sheet) == registered["unique_needed"]
    assert set(sheet[0]) == set(budget.SHEET_FIELDS)
    for row in sheet:
        row.update(status="measured", value="2")
    path = budget.OUT / "outcomes.csv"

    def save(rows):
        with path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, budget.SHEET_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    evaluate = ["evaluate", "trast_h3", str(path), "--registration-sha256", hashed]
    artifact = budget.OUT / "trast_h3_evaluation.json"
    sheet[0].update(status="not_detected", value="")
    save(sheet[:-1])
    budget.main(evaluate)
    partial = json.loads(capsys.readouterr().out)
    assert partial["difference_in_hits"] is None
    assert partial["scored_unique"] == len(sheet) - 2
    assert not artifact.exists()
    sheet[0]["value"] = "0"
    save(sheet)
    with pytest.raises(ValueError, match="unresolved status"):
        budget.main(evaluate)
    sheet[0].update(status="measured", value="1")
    save([*sheet, sheet[0]])
    with pytest.raises(ValueError, match="duplicate"):
        budget.main(evaluate)
    save(sheet)
    budget.main(evaluate)
    result = budget.blind.read_json(artifact)
    for arm, codes in registered["arm_codes"].items():
        assert result["arms"][arm]["observed_hits"] == 2 - (sheet[0]["sample_id"] in codes)
        assert result["arms"][arm]["unresolved"] == 0
    assert "recall" not in json.dumps(result)
    assert result["difference_in_hits"]["vs_sequence_baseline"] == (
        result["arms"]["baseline_plus_structure"]["observed_hits"] -
        result["arms"]["sequence_baseline"]["observed_hits"])
    save(sheet[:-1])
    with pytest.raises(ValueError, match="different contents"):
        budget.main(evaluate)

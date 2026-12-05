"""Lock the development models, register predictions before measurement, then score a full batch."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_target_conditioned_ranker_v1 import weights_top

OUT = ROOT / "results/assay_rank_blind_v1"
RANK = ROOT / "results/assay_rank_within_target_v1"
TAIL = ROOT / "results/assay_tail_transfer_v1"
PLAN = ROOT / "configs/benchmarks/assay_rank_blind_v1.json"
LOCK = OUT / "model_lock.json"
AA = "ACDEFGHIKLMNPQRSTVWY"
ARMS = ("sequence_baseline", "baseline_plus_structure")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish_once(path, data):
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(payload)
        staged = Path(tmp.name)
    try:
        try:
            if os.name == "nt":
                staged.rename(path)  # Windows rename fails if the destination exists.
            else:
                os.link(staged, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"{path.name} already exists with different contents")
    finally:
        staged.unlink(missing_ok=True)


def model_lock():
    sources = [PLAN, Path(__file__).resolve(), RANK / "models.json", RANK / "oof.csv",
               TAIL / "model_parameters.json", ROOT / "scripts/evaluate_target_conditioned_ranker_v1.py",
               ROOT / "data/hf_aux_benchmark_v1/abcdr_binding/curated/trast_set.csv"]
    return {
        "status": "models_locked_awaiting_new_unmeasured_batch",
        "files": {path.relative_to(ROOT).as_posix(): digest(path) for path in sources},
        "candidate_prediction": "Within-target models only. The tail classifiers are archived for provenance.",
    }


def records(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(fields):
            raise ValueError(f"Expected columns {fields}")
        rows = {}
        for row in reader:
            key = row["variant_id"]
            if not key or key != key.strip() or key in rows or None in row:
                raise ValueError("Blank or duplicate variant ID, whitespace, or surplus CSV field")
            values = {name: float(row[name]) for name in fields if name != "variant_id"}
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError("A numeric field is missing or nonfinite")
            rows[key] = values
    if len(rows) < 2:
        raise ValueError("A ranking comparison requires at least two variants")
    return rows


def register(cohort, batch_id, source):
    models = read_json(RANK / "models.json")["targets"][cohort]
    fields = models["baseline_plus_structure"]["features"]
    rows = records(source, ["variant_id", *fields])
    with (RANK / "oof.csv").open(encoding="utf-8", newline="") as stream:
        seen = {r["variant_id"] for r in csv.DictReader(stream) if r["cohort"] == cohort}
    if cohort == "trast_h3":
        with (ROOT / "data/hf_aux_benchmark_v1/abcdr_binding/curated/trast_set.csv").open(
                encoding="utf-8", newline="") as stream:
            seen.update(r["CDRH3"] for r in csv.DictReader(stream))
    if seen.intersection(rows):
        raise ValueError("Batch contains previously exposed variants")
    predicted = {}
    for key, row in sorted(rows.items()):
        if cohort == "d44":
            match = re.fullmatch(rf"[HL]:[1-9][0-9]*:([{AA}])>([{AA}])", key)
            if not match or match[1] == match[2]:
                raise ValueError("Expected a canonical D44 single-substitution ID")
        elif not re.fullmatch(rf"[{AA}]{{11}}", key):
            raise ValueError("Expected an 11-residue HER2 H3 ID")
        predicted[key] = {}
        for name in ARMS:
            model = models[name]
            x = np.array([row[field] for field in model["features"]])
            score = ((x - model["mean"]) / model["scale"]) @ model["coef"] + model["intercept"]
            predicted[key][name] = float(score)
    return {"batch_id": batch_id, "cohort": cohort, "model_lock_sha256": digest(LOCK),
            "features_sha256": digest(source), "predictions": predicted}


def evaluate(registration, measurements):
    if registration["model_lock_sha256"] != digest(LOCK):
        raise ValueError("Model lock differs from the registered version")
    labels = records(measurements, ["variant_id", "binder"])
    predictions = registration["predictions"]
    if predictions.keys() != labels.keys():
        raise ValueError("Full-batch recall requires measurements for precisely the registered IDs")
    keys = sorted(labels)
    n = len(keys)
    k = math.ceil(n / 5)
    truth = weights_top([labels[key]["binder"] for key in keys], k)
    recall = {}
    for name in ARMS:
        selected = weights_top([predictions[key][name] for key in keys], k)
        recall[name] = float(truth @ selected / k)
    return {"status": "one_batch_descriptive", "n": n, "k": k, "recall": recall,
            "gain_vs_sequence": recall[ARMS[1]] - recall[ARMS[0]],
            "random_expected_recall": k / n, "measurements_sha256": digest(measurements)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("lock", help="record checksums before a new batch is enrolled")
    for action in ("register", "evaluate"):
        command = commands.add_parser(action, help="register features" if action == "register" else "score matched outcomes")
        command.add_argument("cohort", choices=("d44", "trast_h3"))
        command.add_argument("batch_id", help="external batch identifier")
        command.add_argument("csv", type=Path)
        if action == "evaluate":
            command.add_argument("--registration-sha256", required=True,
                                 help="receipt digest saved independently before unblinding")
    args = parser.parse_args()
    expected = model_lock()
    if args.action == "lock":
        publish_once(LOCK, expected)
        print(LOCK)
        return
    if read_json(LOCK) != expected:
        raise ValueError("Source or model differs from the registered lock")
    # One prospective batch per cohort in v1. Retries can only reproduce the same receipt.
    receipt = OUT / f"{args.cohort}_registration.json"
    if args.action == "register":
        publish_once(receipt, register(args.cohort, args.batch_id, args.csv))
        print(receipt, digest(receipt))
        return
    if digest(receipt) != args.registration_sha256.lower():
        raise ValueError("Receipt differs from the digest supplied before unblinding")
    registered = read_json(receipt)
    if registered["batch_id"] != args.batch_id or registered["cohort"] != args.cohort:
        raise ValueError("Batch differs from the registration")
    result = evaluate(registered, args.csv)
    result.update(batch_id=args.batch_id, cohort=args.cohort, registration_sha256=digest(receipt))
    output = OUT / f"{args.cohort}_evaluation.json"
    publish_once(output, result)
    print(output)


if __name__ == "__main__":
    main()

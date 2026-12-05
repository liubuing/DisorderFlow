"""Preregister and score an equal-slot comparison when only selected samples can be measured."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import assay_rank_blind_v1 as blind

PLAN = ROOT / "configs/benchmarks/assay_rank_budget_v1.json"
OUT = ROOT / "results/assay_rank_budget_v1"
SHEET_FIELDS = ("batch_id", "sample_id", "endpoint_id", "unit", "status", "value")
UNKNOWN = {"missing", "failed", "censored", "not_detected"}


def csv_rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(fields):
            raise ValueError(f"Expected columns {fields}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed CSV row")
            yield row


def source_inventory(path, predictions):
    if path is None:
        return dict.fromkeys(predictions, "single_library")
    inventory = {}
    for row in csv_rows(path, ("variant_id", "source")):
        key, source = row["variant_id"], row["source"].strip()
        if key in inventory or not source:
            raise ValueError("Duplicate variant ID or missing source")
        inventory[key] = source
    if inventory.keys() != predictions.keys():
        raise ValueError("Inventory must cover exactly the registered feature IDs")
    return inventory


def nominate(predictions, inventory, slots, seed, cohort):
    def ordering(namespace, key):
        payload = json.dumps([seed, cohort, namespace, key], separators=(",", ":"))
        return hashlib.sha256(payload.encode()).digest()

    if not 1 <= slots < len(predictions):
        raise ValueError("Per-arm slots must be positive and smaller than the eligible pool")
    selections = {}
    for arm in blind.ARMS:
        order = sorted(predictions, key=lambda key: (-predictions[key][arm], ordering("tie", key)))
        selections[arm] = order[:slots]
    groups = defaultdict(list)
    for key, source in inventory.items():
        groups[source].append(key)
    n = len(inventory)
    quotas = {source: slots * len(ids) // n for source, ids in groups.items()}
    by_remainder = sorted(groups, key=lambda s: (-(slots * len(groups[s]) % n), ordering("quota", s)))
    for source in by_remainder[:slots - sum(quotas.values())]:
        quotas[source] += 1
    selections["stratified_random"] = [
        key for source in sorted(groups)
        for key in sorted(groups[source], key=lambda key: ordering("random", key))[:quotas[source]]
    ]
    unique_ids = set().union(*selections.values())
    codes = {key: f"S{index:05d}"
             for index, key in enumerate(sorted(unique_ids, key=lambda key: ordering("mask", key)), 1)}
    return selections, codes, quotas


def register(args, plan):
    if not args.endpoint_id.strip() or not args.unit.strip() or not args.batch_id.strip():
        raise ValueError("Batch, assay condition and measurement unit must be explicit")
    if not math.isfinite(args.min_hit) or args.budget < args.slots:
        raise ValueError("A finite threshold and enough unique-sample capacity are required")
    if args.cohort == "trast_h3" and args.sources is None:
        raise ValueError("HER2 enrollment requires the variant_id,source inventory")
    pool = blind.register(args.cohort, args.batch_id, args.features)
    # Do not allow a full-batch trial to switch endpoints after enrollment.
    old = blind.OUT / f"{args.cohort}_registration.json"
    if old.exists() and set(blind.read_json(old)["predictions"]).intersection(pool["predictions"]):
        raise ValueError("Pool overlaps a previously registered full-batch comparison")
    sources = source_inventory(args.sources, pool["predictions"])
    arms, codes, quotas = nominate(pool["predictions"], sources, args.slots, plan["seed"], args.cohort)
    if len(codes) > args.budget:
        raise ValueError(f"The three arms need {len(codes)} unique samples; budget is {args.budget}")
    return {
        "batch_id": args.batch_id, "cohort": args.cohort, "pool_n": len(sources),
        "endpoint_id": args.endpoint_id, "unit": args.unit, "minimum_hit_inclusive": args.min_hit,
        "slots_per_arm": args.slots, "unique_sample_budget": args.budget, "unique_needed": len(codes),
        "unused_capacity": args.budget - len(codes), "seed": plan["seed"],
        "source_counts": dict(sorted(Counter(sources.values()).items())), "random_slots_by_source": quotas,
        "model_lock_sha256": pool["model_lock_sha256"], "features_sha256": pool["features_sha256"],
        "sources_sha256": blind.digest(args.sources) if args.sources else None,
        "protocol_sha256": blind.digest(PLAN), "software_sha256": blind.digest(Path(__file__)),
        "arm_codes": {arm: [codes[key] for key in ids] for arm, ids in arms.items()},
        "private_code_key": {code: key for key, code in codes.items()},
    }


def write_sheet(registration, stream):
    writer = csv.DictWriter(stream, fieldnames=SHEET_FIELDS, lineterminator="\n")
    writer.writeheader()
    for code in sorted(registration["private_code_key"]):
        writer.writerow({"batch_id": registration["batch_id"], "sample_id": code,
                         "endpoint_id": registration["endpoint_id"], "unit": registration["unit"]})


def evaluate(registration, path):
    outcomes = {}
    for row in csv_rows(path, SHEET_FIELDS):
        if any(row[name] != registration[name] for name in ("batch_id", "endpoint_id", "unit")):
            raise ValueError("Unexpected batch, assay condition or units")
        code = row["sample_id"]
        if code not in registration["private_code_key"] or code in outcomes:
            raise ValueError("Unregistered or duplicate sample code")
        status, value = row["status"].strip(), row["value"].strip()
        if status == "measured":
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("A measured result requires a finite value")
            outcomes[code] = number >= registration["minimum_hit_inclusive"]
        elif (status in UNKNOWN or not status) and not value:
            outcomes[code] = None
        else:
            raise ValueError("Use measured with a value or an unresolved status with a blank value")
    complete = all(outcomes.get(code) is not None for code in registration["private_code_key"])
    counts = {}
    for arm, codes in registration["arm_codes"].items():
        values = [outcomes.get(code) for code in codes]
        counts[arm] = {"nominated": len(codes), "observed_hits": values.count(True),
                       "observed_misses": values.count(False), "unresolved": values.count(None)}
    differences = None
    if complete:
        extended = counts["baseline_plus_structure"]["observed_hits"]
        differences = {f"vs_{arm}": extended - counts[arm]["observed_hits"]
                       for arm in ("sequence_baseline", "stratified_random")}
    return {
        "status": "one_batch_descriptive" if complete else "pending_measurements",
        "batch_id": registration["batch_id"], "cohort": registration["cohort"],
        "scored_unique": sum(value is not None for value in outcomes.values()),
        "registered_unique": registration["unique_needed"], "arms": counts,
        "difference_in_hits": differences, "measurements_sha256": blind.digest(path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    register_cmd = commands.add_parser("register", help="freeze a complete unmeasured pool and the selected union")
    register_cmd.add_argument("cohort", choices=("d44", "trast_h3"))
    register_cmd.add_argument("batch_id")
    register_cmd.add_argument("features", type=Path, help="same feature columns as the frozen full-batch rankers")
    register_cmd.add_argument("--sources", type=Path, help="variant_id,source CSV; required for HER2")
    register_cmd.add_argument("--slots", type=int, required=True, help="nominations per arm")
    register_cmd.add_argument("--budget", type=int, required=True, help="maximum unique candidates after reserving controls")
    register_cmd.add_argument("--endpoint-id", required=True, help="specific assay, condition and readout")
    register_cmd.add_argument("--unit", required=True, help="unit of the higher-is-stronger Binder readout")
    register_cmd.add_argument("--min-hit", type=float, required=True, help="inclusive experimental hit threshold")
    for action in ("sheet", "evaluate"):
        command = commands.add_parser(action, help="print coded assay CSV" if action == "sheet" else "score measured union")
        command.add_argument("cohort", choices=("d44", "trast_h3"))
        command.add_argument("--registration-sha256", required=True, help="digest obtained at enrollment")
        if action == "evaluate":
            command.add_argument("measurements", type=Path)
    args = parser.parse_args(argv)
    plan = blind.read_json(PLAN)
    if blind.digest(blind.LOCK) != plan["model_lock_sha256"] or blind.read_json(blind.LOCK) != blind.model_lock():
        raise ValueError("Locked inputs, models or full-batch protocol changed")
    receipt = OUT / f"{args.cohort}_registration.json"
    if args.action == "register":
        blind.publish_once(receipt, register(args, plan))
        print(receipt, blind.digest(receipt))
        return
    if blind.digest(receipt) != args.registration_sha256.lower():
        raise ValueError("Registration differs from the externally retained digest")
    registered = blind.read_json(receipt)
    if (registered["software_sha256"] != blind.digest(Path(__file__)) or
            registered["protocol_sha256"] != blind.digest(PLAN) or registered["cohort"] != args.cohort):
        raise ValueError("Budget protocol, cohort or software changed after registration")
    if args.action == "sheet":
        write_sheet(registered, sys.stdout)
        return
    result = evaluate(registered, args.measurements)
    result["registration_sha256"] = blind.digest(receipt)
    output = OUT / f"{args.cohort}_evaluation.json"
    if output.exists() or result["status"] == "one_batch_descriptive":
        blind.publish_once(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

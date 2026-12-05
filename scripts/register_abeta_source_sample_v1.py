"""Prepare or verify the masked, source-stratified Aβ sample drawn from the two full pools."""

import csv
import hashlib
import json
import math
import secrets
import statistics
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/benchmarks/abeta_source_sample_v1.json"
OUT = ROOT / "results/abeta_source_sample_v1"
MPNN = ROOT / "results/design_v1_20261101/mpnn_designs.json"
ANTIFOLD = ROOT / "results/hf_aux_benchmark_v1/antifold_4hix/antifold_all_scores.csv"
HISTORICAL = ROOT / "experiments/wetlab_bli_v2_20261118/selected_constructs.csv"
KEY = "custodian/sample_key.csv"
FORM = "operator/blank_measurement_form.csv"
ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def get_pools():
    mpnn = json.loads(MPNN.read_bytes())
    if Path(mpnn["pdb"].replace("\\", "/")).stem != "4HIX":
        raise ValueError("Unexpected scaffold")
    pools = {"proteinmpnn": defaultdict(list), "antifold": defaultdict(list)}
    for idx, row in enumerate(mpnn["results"], start=1):
        pools["proteinmpnn"][row["sequence"]].append((idx, float(row["score"])))
    for idx, row in enumerate(read_csv(ANTIFOLD), start=1):
        if row["source"] != "AntiFold" or row["heavy"][95:107] != row["h3"]:
            raise ValueError("Unexpected AntiFold record")
        pools["antifold"][row["h3"]].append((idx, float(row["af_score"])))
    return pools


def select(plan):
    for filename, expected in plan["input_sha256"].items():
        if digest((ROOT / filename).read_bytes()) != expected:
            raise ValueError(f"Source changed: {filename}")
    controls, prior = {}, {}
    for row in read_csv(HISTORICAL):
        if row["role"] == "design":
            prior[row["h3"]] = row["sample_id"]
        elif row["role"] in ("positive_control", "counterfactual_control"):
            value = (row["h3"], row["sample_id"])
            if controls.setdefault(row["role"], value) != value:
                raise ValueError("Shared control identity mismatch")
    if len(controls) != 2 or len(prior) != 18:
        raise ValueError("Historical handoff has unexpected composition")
    pools = get_pools()
    selected, counts = [], {}
    for source, pool in pools.items():
        for h3, _ in controls.values():
            pool.pop(h3, None)
        if any(len(h3) != 12 or set(h3) - ALPHABET for h3 in pool):
            raise ValueError("Invalid variant identifier")
        means = {h3: statistics.mean(score for _, score in rows) for h3, rows in pool.items()}
        if not all(map(math.isfinite, means.values())):
            raise ValueError("A generator score is unavailable")
        # Average ranks for tied means, in the direction used by each historical shortlist.
        order = sorted(means.values(), reverse=(source == "antifold"))
        rank_groups = defaultdict(list)
        for rank, score in enumerate(order, start=1):
            rank_groups[score].append(rank)

        def sampling_key(h3):
            return digest(f"{plan['seed']}|{source}|{h3}".encode()), h3

        chosen = sorted(pool, key=sampling_key)[:plan["slots"][source]]
        if len(chosen) != plan["slots"][source]:
            raise ValueError(f"Insufficient distinct designs in {source}")
        for h3 in chosen:
            selected.append({
                "role": "design", "source": source, "h3": h3,
                "source_data_rows_1based": "|".join(str(idx) for idx, _ in pool[h3]),
                "historical_id_if_present": prior.get(h3, ""),
                "generator_score_mean": means[h3],
                "within_source_rank": statistics.mean(rank_groups[means[h3]]),
            })
        counts[source] = {"eligible_unique": len(pool), "drawn": len(chosen),
                          "also_on_historical_shortlist": sum(h3 in prior for h3 in chosen)}
    if set(pools["proteinmpnn"]) & set(pools["antifold"]):
        raise ValueError("Overlapping strata require an explicit allocation rule")
    for role, (h3, sample_id) in controls.items():
        selected.append({"role": role, "source": "shared", "h3": h3,
                         "historical_id_if_present": sample_id})
    selected.append({"role": "unrelated_control_pending_identity", "source": "shared"})
    return selected, counts


def validate_receipt(directory, expected, registration):
    saved = json.loads((directory / "registration.json").read_bytes())
    if {k: saved[k] for k in registration} != registration:
        raise ValueError("Batch registration does not match the source or protocol")
    for filename in (KEY, FORM):
        if digest((directory / filename).read_bytes()) != saved["artifact_sha256"][filename]:
            raise ValueError(f"Registered artifact changed: {filename}")
    key, form = read_csv(directory / KEY), read_csv(directory / FORM)
    fields = list(key[0].keys())
    fields.remove("blind_id")
    expected_rows = sorted(tuple(str(row.get(f, "")) for f in fields) for row in expected)
    if sorted(tuple(row[f] for f in fields) for row in key) != expected_rows:
        raise ValueError("Registered sample assignment differs from the draw")
    codes = sorted(row["blind_id"] for row in key)
    if len(set(codes)) != len(expected) or codes != sorted(row["blind_id"] for row in form):
        raise ValueError("Blind key and operator form have different sample codes")
    if any(v for row in form for k, v in row.items() if k != "blind_id"):
        raise ValueError("Master operator form is not blank")


def main():
    plan = json.loads(PLAN.read_bytes())
    selected, counts = select(plan)
    registration = {
        "target": plan["target"], "stage": "sample_draw_registered_before_measurement",
        "protocol_sha256": digest(PLAN.read_bytes()), "script_sha256": digest(Path(__file__).read_bytes()),
        "inputs_sha256": plan["input_sha256"], "cohorts": counts,
        "designs": sum(v["drawn"] for v in counts.values()), "identified_controls": 2,
        "unassigned_control_slots": 1, "results_at_registration": 0,
        "pending": ["facility contact and schedule", "construct review", "unrelated control identity",
                    "facility-specific measurement and hit criteria before unblinding"],
        "operator_handoff": "Make a working copy of operator/blank_measurement_form.csv. Custodian retains the sample key and registration digest. No specimens are recorded as prepared.",
        "ranking_scope": "Source scores archived within each generator only. Full-pool recall cannot be recovered from partial measurements.",
    }
    if not OUT.exists():
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=OUT.parent) as temp:
            bundle = Path(temp) / "batch"
            masked = list(selected)
            secrets.SystemRandom().shuffle(masked)
            rows = [dict(blind_id=f"ABR-{i:03d}", **row) for i, row in enumerate(masked, 1)]
            fields = ["blind_id", "role", "source", "h3", "source_data_rows_1based",
                      "historical_id_if_present", "generator_score_mean", "within_source_rank"]
            write_csv(bundle / KEY, fields, rows)
            write_csv(bundle / FORM, ["blind_id", "measurement_status", "readout", "unit", "raw_data_reference"],
                      [{"blind_id": row["blind_id"]} for row in rows])
            artifacts = {f: digest((bundle / f).read_bytes()) for f in (KEY, FORM)}
            (bundle / "registration.json").write_text(
                json.dumps(dict(registration, artifact_sha256=artifacts), indent=2) + "\n", encoding="utf-8")
            validate_receipt(bundle, selected, registration)
            try:
                bundle.rename(OUT)
            except OSError:
                if not OUT.is_dir():
                    raise
    validate_receipt(OUT, selected, registration)
    print(OUT / "registration.json", digest((OUT / "registration.json").read_bytes()))


if __name__ == "__main__":
    main()

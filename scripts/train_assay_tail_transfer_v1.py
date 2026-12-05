"""Run the offline, three-target development protocol for assay-tail transfer."""

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/benchmarks/assay_tail_transfer_v1.json"
SOURCE = ROOT / "results/pae_v2_confcal_v1"
OUT = ROOT / "results/assay_tail_transfer_v1"
TARGETS = ("1mlc", "1n8z", "2fjg")
MODELS = ("af2", "boltz2", "chai1")
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(path, expected):
    data = path.read_bytes()
    require(sha256(data) == expected, f"File digest changed: {path}")
    return data


def structural_scores(protocol):
    selected = {target: {} for target in TARGETS}
    for model in MODELS:
        data = checked_bytes(SOURCE / model / f"{model}_results.jsonl",
                             protocol["score_table_sha256"][model])
        for line in data.splitlines():
            row = json.loads(line)
            if row["target"] not in selected:
                continue
            stem = row["stem"]
            values = selected[row["target"]].setdefault(stem, {})
            require(model not in values, f"Duplicate score: {model} {stem}")
            require(row.get("success", True), f"Unsuccessful inference: {model} {stem}")
            value = float(row["iptm"])
            require(0 <= value <= 1, f"Missing or invalid ipTM: {model} {stem}")
            values[model] = (row["arm"], row["binding_score"], value)
    return selected


def audited_target(target, protocol, panel, scores, endpoint):
    csv_path = ROOT / f"data/abbibench_raw_v1/{target}.csv"
    target_info = protocol["targets"][target]
    data = checked_bytes(csv_path, target_info["csv_sha256"])
    records = list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
    pairs = {}
    for row in records:
        pair = (row["heavy_chain_seq"].strip(), row["light_chain_seq"].strip())
        require(all(chain and set(chain) <= AMINO_ACIDS for chain in pair),
                f"Unexpected sequence in {target}")
        score = float(row["binding_score"])
        require(math.isfinite(score), f"Missing or nonfinite experimental score in {target}")
        if pair in pairs:
            require(pairs[pair] == score, f"Conflicting duplicate in {target}")
        pairs[pair] = score

    ordered = sorted(pairs, key=lambda pair: (-pairs[pair], *pair))
    k = protocol["samples_per_tail"]
    require(len(pairs) == panel["n_deduped"] and len(pairs) >= 2 * k, f"Wrong pool size: {target}")
    arms = {"binders": ordered[:k], "non_binders": ordered[::-1][:k]}
    indexed = {row["stem"]: row for row in panel["records"]}
    require(len(indexed) == len(panel["records"]) == 2 * k, f"Unexpected panel: {target}")
    require(set(indexed) == set(scores), f"Missing or extra structure results: {target}")
    examples = []
    tail_audit = {}
    for arm, group in arms.items():
        for rank, (heavy, light) in enumerate(group, start=1):
            stem = f"{target}_{arm}_{rank:02}"
            ref = indexed[stem]
            bundle_path = SOURCE / "inputs" / target / f"{stem}.json"
            bundle = json.loads(checked_bytes(bundle_path, ref["json_sha256"]))
            score = pairs[(heavy, light)]
            require((bundle["heavy_seq"], bundle["light_seq"]) == (heavy, light),
                    f"Panel/source sequence mismatch: {stem}")
            require((bundle["target"], bundle["arm"], bundle["rank"]) == (target, arm, rank)
                    and arm == ref["arm"]
                    and score == ref["binding_score"] == bundle["binding_score"],
                    f"Panel/source label mismatch: {stem}")
            example = {"target": target, "sample_id": sha256(f"{heavy}|{light}".encode("ascii")),
                       "upper_tail": int(arm == "binders"), "assay_score": score}
            for chain_name, sequence in (("heavy", heavy), ("light", light)):
                example[f"{chain_name}_length"] = len(sequence)
                for name, residues in protocol["features"]["residue_sets"].items():
                    fraction = sum(sequence.count(aa) for aa in residues) / len(sequence)
                    example[f"{chain_name}_{name}_fraction"] = fraction
            for model in MODELS:
                saved_arm, saved_score, iptm = scores[stem][model]
                require((saved_arm, saved_score) == (arm, score), f"Score row mismatch: {stem}")
                example[f"{model}_iptm"] = iptm
            examples.append(example)
        values = [pairs[pair] for pair in group]
        tail_audit["upper" if arm == "binders" else "lower"] = {
            "n": len(group), "min": min(values), "max": max(values),
            "cut_ties_excluded": sum(pairs[p] == values[-1] for p in ordered) - values.count(values[-1]),
        }
    require(tail_audit["upper"]["min"] > tail_audit["lower"]["max"], "Overlapping score tails")
    audit = {"target_name": target_info["name"], "raw_rows": len(records), "unique_pairs": len(pairs),
             "exact_duplicates_removed": len(records) - len(pairs), "source_sha256": sha256(data),
             "audited_bundles": len(examples), "matched_predictions_per_model": len(examples),
             "measurement_class": endpoint["measurement_class"], "direction": endpoint["direction"],
             "source_limitations": endpoint["unresolved"], "replicate_id_present": endpoint["replicate_id_present"],
             "censoring_column_present": endpoint["censoring_column_present"], "tails": tail_audit}
    return examples, audit


def matrix(rows, features):
    return np.array([[row[name] for name in features] for row in rows], dtype=float)


def fit(rows, features, options):
    x = matrix(rows, features)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=options["C"], max_iter=options["max_iter"], solver=options["solver"],
                               class_weight=options["class_weight"])
    model.fit(scaler.transform(x), [row["upper_tail"] for row in rows])
    require(max(model.n_iter_) < model.max_iter, "Logistic regression did not converge")
    return {"feature_order": features, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coefficients": model.coef_[0].tolist(), "intercept": model.intercept_[0].item()}


def decision_scores(rows, params):
    x = matrix(rows, params["feature_order"])
    return ((x - params["mean"]) / params["scale"]) @ params["coefficients"] + params["intercept"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def excluded_inventory(config):
    source = config["excluded_endpoint_inventory"]
    data = checked_bytes(ROOT / source["path"], source["sha256"])
    records = list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
    require(len({r["record_id"] for r in records}) == len(records), "Duplicate endpoint record")
    return {"source": source["path"], "sha256": sha256(data), "n": len(records),
            "counts_by_endpoint_type": dict(Counter(r["status"] for r in records)),
            "n_used_for_fitting_or_scoring": 0, "reason": "Incomparable assay and endpoint types"}


def main():
    config = json.loads(PROTOCOL.read_bytes())
    require(set(config["targets"]) == set(TARGETS) and set(config["score_table_sha256"]) == set(MODELS),
            "This protocol only supports its three registered targets and structure scores")
    panel = json.loads(checked_bytes(SOURCE / "panel.json", config["panel_sha256"]))
    dictionary = json.loads(checked_bytes(ROOT / "data/abbibench_sequence_mapping_v1/endpoint_dictionary.json",
                                          config["endpoint_dictionary_sha256"]))
    endpoints = {row["assay_name"]: row for row in dictionary["rows"] if row["assay_name"] in TARGETS}
    scores = structural_scores(config)
    rows, audit = [], {}
    for target in TARGETS:
        examples, audit[target] = audited_target(target, config, panel["targets"][target], scores[target],
                                                 endpoints[target])
        rows.extend(examples)
    require(len({row["sample_id"] for row in rows}) == len(rows), "Duplicate pair across folds")
    sequence = config["features"]["sequence"]
    structure = config["features"]["structure_extension"]
    require(structure == [f"{model}_iptm" for model in MODELS], "Invalid structure features")
    allowed_sequence = [f"{chain}_{field}" for chain in ("heavy", "light")
                        for field in ("length", "aromatic_fraction", "charged_fraction")]
    require(sequence == allowed_sequence, "Only declared sequence descriptors may enter fitting")
    arms = {"sequence": sequence, "sequence_plus_iptm": sequence + structure}
    folds, out_of_fold = {}, []
    for target in TARGETS:
        train = [row for row in rows if row["target"] != target]
        test = [row for row in rows if row["target"] == target]
        fitted = {arm: fit(train, features, config["fit"]) for arm, features in arms.items()}
        predictions = {arm: decision_scores(test, params) for arm, params in fitted.items()}
        predictions.update({name: [row[name] for row in test] for name in structure})
        auc = {name: float(roc_auc_score([row["upper_tail"] for row in test], values))
               for name, values in predictions.items()}
        folds[target] = {"train_n": len(train), "test_n": len(test), "auroc": auc,
                         "added_structure_delta_auroc": auc["sequence_plus_iptm"] - auc["sequence"]}
        for index, example in enumerate(test):
            output = {key: example[key] for key in ("target", "sample_id", "assay_score", "upper_tail")}
            output.update({name: float(values[index]) for name, values in predictions.items()})
            out_of_fold.append(output)
    metrics = [*arms, *structure]
    macro_auc = {name: float(np.mean([fold["auroc"][name] for fold in folds.values()])) for name in metrics}
    full = {arm: fit(rows, features, config["fit"]) for arm, features in arms.items()}
    provenance = {"protocol_sha256": sha256(PROTOCOL.read_bytes()), "script_sha256": sha256(Path(__file__).read_bytes()),
                  "numpy_version": np.__version__, "sklearn_version": sklearn.__version__,
                  "python_version": sys.version.split()[0]}
    summary = {"status": config["status"], "endpoint": config["endpoint"], "targets": list(TARGETS),
               "held_target_folds": folds, "equal_target_mean_auroc": macro_auc,
               "mean_added_structure_delta_auroc": macro_auc["sequence_plus_iptm"] - macro_auc["sequence"],
               "independent_blind_results": 0, "automatic_candidate_selection": False, **provenance}
    excluded = excluded_inventory(config)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "label_audit.json", {"dataset_revision": dictionary["revision"], "targets": audit,
                                         "cross_target_exact_pair_overlap": 0,
                                         "excluded_datasets": {"abeta": excluded}, **provenance})
    write_json(OUT / "model_parameters.json", {"status": config["status"], "targets": list(TARGETS),
                                              "n": len(rows), "fit": config["fit"], "arms": full,
                                              "score": "signed logit for selected assay tails", **provenance})
    with (OUT / "oof_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_of_fold[0]))
        writer.writeheader()
        writer.writerows(out_of_fold)
    write_json(OUT / "summary.json", summary)
    print(json.dumps({"n": len(rows), "folds": folds, "macro_auroc": macro_auc}, indent=2))


if __name__ == "__main__":
    main()

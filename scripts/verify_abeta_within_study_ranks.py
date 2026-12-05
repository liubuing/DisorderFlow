"""Compare archived antibody scores to primary measurements within each assay."""

import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "experiments/abeta_within_study_rank_v1"
SNAPSHOT = ROOT / "results/target_conditioned_abeta_pairs_v2/evaluation.json"
PANEL = ROOT / "experiments/abeta_pairs_panel_v2/panel.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scores(source):
    if sha256(SNAPSHOT) != source["score_snapshot_sha256"]:
        raise ValueError("The historical prediction file has changed")
    snapshot = json.loads(SNAPSHOT.read_bytes())
    digests = snapshot["input_digests"]
    if sha256(PANEL) != digests["panel"]:
        raise ValueError("The original pair manifest has changed")

    pairs = {p["pair_id"]: p for p in snapshot["pairs"]}
    manifest = {p["pair_id"]: p for p in json.loads(PANEL.read_bytes())["pairs"]}
    aliases = source["historical_pair_ids"]
    if len(set(aliases.values())) != len(aliases):
        raise ValueError("A scored antibody has multiple aliases")
    metadata = {}
    for name, pid in aliases.items():
        record = pairs[pid]
        spec = manifest[pid]["structure"]
        if sha256(ROOT / spec["path"]) != digests["structures"][pid]:
            raise ValueError(f"Changed coordinate file for {name}")
        if record["contacts_lt_8A"] <= 0:
            raise ValueError(f"Missing H3 contacts for {name}")
        metadata[name] = {"pdb": Path(spec["path"]).stem, "heavy_chain": spec["heavy_chain"],
                          "antigen_chain": spec["antigen_chain"], "contacts_lt_8A": record["contacts_lt_8A"],
                          "h3_verified_by": record["h3_source"]}

    # v2 stores numeric predictions in the order of its scored rows within the pool.
    pool = snapshot["pools"]["expanded"]
    raw_scores = {}
    for arm, data in pool["arms"].items():
        scores = dict(zip(pairs.keys(), data["predictions"], strict=True))
        ordered_ids = data["predicted_order_strongest_first"]
        if (len(ordered_ids) != len(scores) or set(ordered_ids) != set(scores)
                or [scores[pid] for pid in ordered_ids] != sorted(scores.values(), reverse=True)):
            raise ValueError(f"Score-to-antibody mapping failed for {arm}")
        raw_scores[arm] = {name: scores[pid] for name, pid in aliases.items()}
    return raw_scores, metadata, {name: pairs[pid]["h3_sequence"] for name, pid in aliases.items()}


def compare(kd, scores):
    names = list(kd)
    measured = [-kd[name] for name in names]
    predicted = [scores[name] for name in names]
    if not all(math.isfinite(x) for x in predicted + measured):
        raise ValueError("Invalid score or measurement")
    comparison = {"concordant": 0, "discordant": 0, "tied": 0}
    for a, b in combinations(names, 2):
        direction = (scores[a] - scores[b]) * (kd[b] - kd[a])
        if direction > 0:
            comparison["concordant"] += 1
        elif direction < 0:
            comparison["discordant"] += 1
        else:
            comparison["tied"] += 1
    order = sorted(names, key=scores.get, reverse=True)
    return {"scores": {name: scores[name] for name in names}, "descending_score_order": order,
            "pair_counts": comparison, "spearman_vs_stronger_binding": float(spearmanr(measured, predicted).statistic)}


def main():
    input_path = WORK / "measurements.json"
    source = json.loads(input_path.read_bytes())
    scores, structures, h3 = load_scores(source)
    groups = {}
    for group in source["endpoint_groups"]:
        published = group["kd_nM"]
        all_names = set(published) | set(group.get("not_detected", []))
        if all_names - structures.keys() - source["unscored_antibodies"].keys():
            raise ValueError(f"Unmapped antibody in {group['id']}")
        kd = {name: value for name, value in published.items() if name in structures}
        if len({h3[name] for name in kd}) != len(kd) or not all(v > 0 for v in kd.values()):
            raise ValueError(f"Expected distinct H3s and positive KD in {group['id']}")
        groups[group["id"]] = {
            "source": group["source"], "assay": group["assay"],
            "measured_kd_nM_scored_subset": kd, "excluded_missing_score": sorted(all_names - kd.keys()),
            "measured_order_strongest_first_in_subset": sorted(kd, key=kd.get),
            "strongest_reported_point_in_entire_assay": min(published, key=published.get),
            "arms": {arm: compare(kd, values) for arm, values in scores.items()},
        }

    result = {"scope": "Retrospective within-assay ordering of published positive measurements. "
                       "Groups can share antibodies; no pooled accuracy or binder classification.",
              "snapshot_sha256": sha256(SNAPSHOT), "measurements_sha256": sha256(input_path),
              "distinct_scored_antibodies": len(structures), "structures": structures, "groups": groups}
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    (WORK / "evaluation.json").write_text(payload, encoding="utf-8", newline="\n")
    for gid, group in groups.items():
        print(gid, {arm: r["pair_counts"] for arm, r in group["arms"].items()})


if __name__ == "__main__":
    main()

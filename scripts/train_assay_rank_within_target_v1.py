"""Fit the prespecified, within-library retrospective screen-ranking comparison."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
import sklearn
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_target_conditioned_ranker_v1 import weights_top

PROTOCOL = ROOT / "configs/benchmarks/assay_rank_within_target_v1.json"
OUTPUT = ROOT / "results/assay_rank_within_target_v1"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_variants(cohort, spec):
    path = ROOT / spec["source"]
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"Unexpected score table digest: {path}")
    raw = pd.read_csv(path, keep_default_na=False)
    numeric = ["binder", spec["sequence_feature"], spec["structure_feature"]]
    if not np.isfinite(raw[numeric].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite measurements in {cohort}")
    if cohort == "d44":
        raw["variant_id"] = (raw.chain + ":" + raw.position.astype(str) + ":"
                             + raw.wt + ">" + raw.mut)
    elif cohort == "trast_h3":
        raw["variant_id"] = raw.h3
    else:
        raise ValueError(f"Unknown cohort: {cohort}")
    by_id = raw.groupby("variant_id", sort=True)
    frame = by_id[numeric].mean()
    frame["source_rows"] = by_id.size()
    if cohort == "d44":
        frame["group_id"] = [key.rsplit(":", 1)[0] for key in frame.index]
    else:
        seqs = list(frame.index)
        if not all(len(seq) == 11 for seq in seqs):
            raise ValueError("Unexpected H3 length in the fixed-library table")
        residues = np.asarray([list(seq.encode("ascii")) for seq in seqs])
        distances = np.rint(pdist(residues, "hamming") * residues.shape[1])
        _, components = connected_components(squareform(distances) <= 1, directed=False)
        frame["group_id"] = pd.Series(seqs, index=seqs).groupby(components).transform("min")
    return frame.reset_index()


def fit_model(frame, features, alpha):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="svd"))
    return model.fit(frame[features], frame["binder"])


def evaluate(frame, arms, fraction):
    n = len(frame)
    budget = int(np.ceil(n * fraction))
    y = frame["binder"].to_numpy()
    measured_top = weights_top(y, budget)
    metrics = {"n": n, "budget": budget, "random_expected_recall": budget / n}
    for arm in arms:
        predictions = frame[arm].to_numpy()
        overlap = float(measured_top @ weights_top(predictions, budget))
        rho = scipy.stats.spearmanr(y, predictions).statistic if np.ptp(predictions) and np.ptp(y) else None
        metrics[arm] = {"recall": overlap / budget, "tie_averaged_recovered": overlap,
                        "spearman": float(rho) if rho is not None else None}
    metrics["recall_gain_vs_sequence"] = metrics["baseline_plus_structure"]["recall"] - metrics["sequence_baseline"]["recall"]
    return metrics


def train(cohort, protocol):
    spec = protocol["cohorts"][cohort]
    frame = load_variants(cohort, spec)
    baseline = [spec["sequence_feature"]]
    arms = {"sequence_baseline": baseline, "baseline_plus_structure": baseline + [spec["structure_feature"]]}
    predictions = frame[["variant_id", "group_id", "source_rows", "binder"]].copy()
    predictions.insert(0, "cohort", cohort)
    predictions["fold"] = 0
    folds = []
    splitter = GroupKFold(n_splits=protocol["n_folds"])
    for fold, (train_ids, test_ids) in enumerate(splitter.split(frame, groups=frame.group_id), start=1):
        training, test = frame.iloc[train_ids], frame.iloc[test_ids]
        shared = set(training.group_id).intersection(test.group_id)
        if shared or (predictions.loc[test.index, "fold"] != 0).any():
            raise ValueError("A group crossed folds or a variant received two test assignments")
        predictions.loc[test.index, "fold"] = fold
        for arm, features in arms.items():
            model = fit_model(training, features, protocol["ridge_alpha"])
            predictions.loc[test.index, arm] = model.predict(test[features])
        scores = evaluate(predictions.loc[test.index], arms, protocol["budget_fraction"])
        folds.append({"fold": fold, "train_groups": training.group_id.nunique(),
                      "test_groups": test.group_id.nunique(), "shared_groups": len(shared), **scores})
    if (predictions.fold == 0).any() or predictions.isna().any().any():
        raise ValueError("Incomplete out-of-fold predictions")

    macro = {"random_expected_recall": float(np.mean([f["random_expected_recall"] for f in folds]))}
    for arm in arms:
        macro[arm] = float(np.mean([f[arm]["recall"] for f in folds]))
    macro["recall_gain_vs_sequence"] = macro["baseline_plus_structure"] - macro["sequence_baseline"]
    details = {
        "rows": int(frame.source_rows.sum()), "variants": len(frame),
        "duplicate_variant_ids_averaged": int((frame.source_rows > 1).sum()),
        "groups": frame.group_id.nunique(), "largest_group": int(frame.group_id.value_counts().max()),
        "folds": folds, "primary_mean_fold_recall": macro,
        "descriptive_pooled_oof": evaluate(predictions, arms, protocol["budget_fraction"]),
    }
    fitted = {}
    for arm, features in arms.items():
        model = fit_model(frame, features, protocol["ridge_alpha"])
        standardizer, ridge = model.steps[0][1], model.steps[1][1]
        fitted[arm] = {"features": features, "mean": standardizer.mean_.tolist(),
                       "scale": standardizer.scale_.tolist(), "coef": ridge.coef_.tolist(),
                       "intercept": float(ridge.intercept_)}
        restored = (frame[features].to_numpy() - standardizer.mean_) / standardizer.scale_
        np.testing.assert_allclose(restored @ ridge.coef_ + ridge.intercept_,
                                   model.predict(frame[features]), rtol=1e-12, atol=1e-12)
    return details, predictions, fitted


def save_bundle(files):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as temporary:
        prepared = Path(temporary) / "bundle"
        prepared.mkdir()
        for filename, content in files.items():
            (prepared / filename).write_bytes(content.encode("utf-8"))
        if OUTPUT.exists():
            for filename in files:
                if (OUTPUT / filename).read_bytes() != (prepared / filename).read_bytes():
                    raise ValueError(f"Existing run differs: {filename}")
        else:
            prepared.rename(OUTPUT)


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    common = {"classification": protocol["classification"], "protocol_sha256": sha256(PROTOCOL),
              "script_sha256": sha256(Path(__file__)), "deployment": False, "blind_evaluation": False}
    summary = {**common, "sources_sha256": {k: v["sha256"] for k, v in protocol["cohorts"].items()},
               "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
                            "sklearn": sklearn.__version__}, "targets": {}}
    models = {**common, "targets": {}}
    tables = []
    for cohort in protocol["cohorts"]:
        result, table, parameters = train(cohort, protocol)
        summary["targets"][cohort] = result
        models["targets"][cohort] = parameters
        tables.append(table)
    files = {name: json.dumps(obj, indent=2, allow_nan=False) + "\n"
             for name, obj in (("evaluation.json", summary), ("models.json", models))}
    files["oof.csv"] = pd.concat(tables).to_csv(index=False, lineterminator="\n")
    save_bundle(files)
    for cohort, result in summary["targets"].items():
        print(cohort, result["primary_mean_fold_recall"])


if __name__ == "__main__":
    main()

"""Compare archived screening metrics to Figure 3A EC50 within its five measured variants."""

import csv
import io
import json
import math
from itertools import combinations
from xml.etree import ElementTree

from scipy.stats import spearmanr


PREFIX = "druglike-abeta-antibodies-50c9a2c3ee4c35515f1f7bbe134ed2fb0b675785/"
VARIANTS = ("97A3", "97A5", "97A7", "97A34", "97A35")
ROUNDS = {"R2": 1001, "R3": 1003, "R5": 1005, "R6": 1007, "R7": 1009}


def _csv(archive, path):
    text = archive.read(PREFIX + path).decode("utf-8-sig")
    return csv.reader(io.StringIO(text))


def _archived_table(archive):
    """Read only the saved pandas table in the notebook's output."""
    notebook = json.loads(archive.read(PREFIX + "notebooks/figure-S8.ipynb"))
    html = "".join(notebook["cells"][4]["outputs"][0]["data"]["text/html"])
    table = ElementTree.fromstring(html[html.index("<table"):html.index("</table>") + 8])
    header = [entry.text for entry in table.find("thead/tr")]
    records = {}
    for row in table.findall("tbody/tr"):
        record = dict(zip(header, [entry.text for entry in row], strict=True))
        records[record["Clone"]] = record
    if set(records) != {"97", *VARIANTS}:
        raise ValueError("Unexpected clone set in Figure S8")
    return records


def _frequencies(archive, sequences):
    """Reconstruct pooled frequencies of the included clones, including the hidden R7 column."""
    by_round = {}
    allowed = set()
    for name, number in ROUNDS.items():
        repeats = []
        for rep in (1, 2):
            path = f"data/ngs_data/Rep_{rep}/DMD_data/"
            total = int(next(_csv(archive, path + f"Count_{number}.csv"))[0])
            counts = {clone: round(float(fraction) * total)
                      for clone, fraction in _csv(archive, path + f"Mutation_{number}.csv")}
            repeats.append(counts)
        by_round[name] = repeats
        allowed.update(repeats[0].keys() & repeats[1].keys())
    allowed = {clone for clone in allowed if "*" not in clone}
    result = {}
    for name, repeats in by_round.items():
        total = sum(rep.get(clone, 0) for rep in repeats for clone in allowed)
        result[name] = {
            clone: sum(rep.get(seq, 0) for rep in repeats) / total
            for clone, seq in sequences.items()
        }
    return result, len(allowed)


def screening_audit(archive):
    """Return a JSON-serializable audit. The input is the opened pinned author ZIP."""
    stored = _archived_table(archive)
    names = _csv(archive, "data/clone_names.csv")
    next(names)
    mapped = {name: sequence for sequence, name in names if name in stored}
    fits_path = PREFIX + "results/Figure-3-Fits.csv"
    fits = {row[""]: float(row["EC50"]) for row in csv.DictReader(
        io.StringIO(archive.read(fits_path).decode("utf-8-sig")))}
    frequency, n_eligible = _frequencies(archive, mapped)
    results = {}
    metric_ids = ("pserm", "frequency", "global_enrichment", "local_enrichment")
    for clone, table_row in stored.items():
        if table_row[None] != mapped[clone] or abs(float(table_row["EC50"]) - fits[clone]) > 5.1e-7:
            raise ValueError("Figure S8 identity or EC50 disagrees with the source CSV")
        row = {"EC50_nM": fits[clone]}
        for name, previous in (("R6", "R5"), ("R7", "R6")):
            f = frequency[name][clone]
            ger = math.log2(f / frequency["R2"][clone])
            ler = math.log2(f / frequency[previous][clone])
            for column, recomputed in (("ger", ger), ("ler", ler), ("freq", f)):
                key = f"{name}_{column}"
                if key in table_row and abs(float(table_row[key]) - recomputed) > 5.1e-7:
                    raise ValueError(f"NGS counts disagree with displayed {clone} {key}")
            row[name] = dict(zip(metric_ids, (float(table_row[f"{name}_score"]), f, ger, ler), strict=True))
        results[clone] = row

    measured = [-fits[clone] for clone in VARIANTS]  # Larger is stronger.
    comparisons = {}
    for name in ("R6", "R7"):
        comparisons[name] = {}
        for metric in metric_ids:
            scores = [results[clone][name][metric] for clone in VARIANTS]
            products = [(scores[i] - scores[j]) * (measured[i] - measured[j])
                        for i, j in combinations(range(len(scores)), 2)]
            comparisons[name][metric] = {
                "spearman_vs_stronger_binding": float(spearmanr(scores, measured).statistic),
                "concordant_pairs": sum(p > 0 for p in products),
                "tied_pairs": sum(p == 0 for p in products),
                "total_pairs": len(products),
                "highest_scoring": [c for c, s in zip(VARIANTS, scores) if s == max(scores)],
            }
    return {
        "scope": "Five author-selected variants, compared to their separate bead-based IgG EC50 fits. "
                 "WT is listed as a reference but excluded from all correlations; the two clinical controls "
                 "are outside this screening library. This is descriptive, conditional on selection.",
        "input": "Figure-S8.ipynb cached cell 4 (PSERM at displayed precision); "
                 "clone_names.csv, Figure-3-Fits.csv and two replicate NGS frequency/count tables. "
                 "Global enrichment is log2(R6 or R7 / R2); local enrichment is log2(round / previous round).",
        "post_filter_sequence_count_for_frequency_denominators": n_eligible,
        "observed_order_lower_EC50_first": sorted(VARIANTS, key=fits.__getitem__),
        "rows": results, "five_variant_comparisons": comparisons,
    }

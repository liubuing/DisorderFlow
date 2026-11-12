#!/usr/bin/env python
"""Evaluate a trained ASCA adapter on held-out antigen clusters.

Reported per split (test is the headline; train is a sanity check):
  - native H3 CE / accuracy, adapter vs frozen ProteinMPNN base logits
  - antigen-swap dCE = CE(swap) - CE(correct) and sign accuracy
  - CDR-swap dCE and sign accuracy
  - contact AUPRC/AUROC and precision@10
  - same-composition identity shuffle control (does position matter?)
  - cluster bootstrap CIs over antigen clusters

Usage:
  python scripts/evaluate_antigen_adapter.py \
      --adapter data/antigen_swap_v1/adapter.pt \
      --index data/antigen_swap_v1/features/index.json \
      --manifest data/antigen_swap_v1/manifest.json \
      --out data/antigen_swap_v1/eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from modules.antigen_adapter import AntigenAdapter  # noqa: E402
from train_antigen_adapter import collate, load_items, move  # noqa: E402

RNG = np.random.default_rng(20261112)


def load_adapter(path: Path, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    args = payload.get("args", {})
    model = AntigenAdapter(int(args.get("dim", 64)), int(args.get("heads", 4)),
                           dropout=float(args.get("dropout", 0.1)),
                           use_antigen=bool(args.get("use_antigen", True)))
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return model, payload


def per_record(model, items, device, batches=8):
    """Score each record individually; return list of dicts."""
    records = []
    for start in range(0, len(items), batches):
        chunk = items[start:start + batches]
        batch = move(collate(chunk), device)
        with torch.no_grad():
            logits, contact_logits, _ = model(
                batch["base_logits"], batch["distance"], batch["ag_aa"],
                batch["mask_h3"], batch["mask_ag"])
            logits_swap, _, _ = model(
                batch["base_logits"], batch["distance"], batch["ag_swaps"][:, 0],
                batch["mask_h3"], batch["mask_ag"])
            # identity-shuffle control: same antigen composition, permuted positions
            ag_perm_pad = torch.zeros_like(batch["ag_aa"])
            for row in range(ag_perm_pad.shape[0]):
                length = int(batch["mask_ag"][row].sum())
                ag_perm_pad[row, :length] = batch["ag_aa"][row][
                    torch.randperm(length, device=device)]
            logits_perm, _, _ = model(
                batch["base_logits"], batch["distance"], ag_perm_pad,
                batch["mask_h3"], batch["mask_ag"])
            # null-identity control: constant antigen composition, same geometry
            ag_null = torch.zeros_like(batch["ag_aa"])
            logits_null, _, _ = model(
                batch["base_logits"], batch["distance"], ag_null,
                batch["mask_h3"], batch["mask_ag"])
        for row, item in enumerate(chunk):
            n = int(batch["mask_h3"][row].sum())
            m = int(batch["mask_ag"][row].sum())
            mask = batch["mask_h3"][row]
            native = batch["native_aa"][row][mask]
            base = batch["base_logits"][row][mask]
            pred = logits[row][mask]
            swap = logits_swap[row][mask]
            perm = logits_perm[row][mask]
            cdr = batch["cdr_swap_aa"][row][mask]
            contacts = batch["contacts"][row][:n, :m]
            scores = torch.sigmoid(contact_logits[row][:n, :m]).cpu().numpy()
            swap_valid = bool(
                (batch["ag_swaps"][row, 0, :m] != batch["ag_aa"][row, :m]).any())

            ce = F.cross_entropy(pred, native).item()
            ce_swap = F.cross_entropy(swap, native).item()
            ce_perm = F.cross_entropy(perm, native).item()
            ce_null = F.cross_entropy(logits_null[row][mask], native).item()
            ce_cdr = F.cross_entropy(pred, cdr).item()
            base_ce = F.cross_entropy(base, native).item()
            records.append({
                "id": item["id"], "split": item["split"],
                "n_h3": n, "n_ag": m,
                "n_contacts": float(contacts.sum().item()),
                "ce": ce, "ce_swap": ce_swap, "ce_perm": ce_perm, "ce_null": ce_null,
                "ce_cdr": ce_cdr, "base_ce": base_ce,
                "acc": float((pred.argmax(-1) == native).float().mean()),
                "base_acc": float((base.argmax(-1) == native).float().mean()),
                "swap_valid": swap_valid,
                "swap_delta": (ce_swap - ce) if swap_valid else None,
                "perm_delta": ce_perm - ce,
                "null_delta": ce_null - ce,
                "cdr_delta": ce_cdr - ce,
                "contact_auprc": (average_precision_score(
                    contacts.cpu().numpy().ravel(), scores.ravel())
                    if 0 < contacts.sum() < contacts.numel() else None),
                "contact_auroc": (roc_auc_score(
                    contacts.cpu().numpy().ravel(), scores.ravel())
                    if 0 < contacts.sum() < contacts.numel() else None),
                "_contacts": contacts.cpu().numpy().ravel(),
                "_scores": scores.ravel(),
            })
    return records


def boot_ci(values, clusters, n_boot=2000, seed=20261112):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    by_cluster = defaultdict(list)
    for value, cluster in zip(values, clusters):
        by_cluster[cluster].append(value)
    names = list(by_cluster)
    means = []
    for _ in range(n_boot):
        picked = rng.choice(len(names), size=len(names), replace=True)
        sample = [v for i in picked for v in by_cluster[names[i]]]
        if sample:
            means.append(float(np.mean(sample)))
    if not means:
        return None
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize(records, clusters):
    out = {"n": len(records)}
    for key in ("ce", "base_ce", "ce_perm", "ce_null", "acc", "base_acc",
                "swap_delta", "perm_delta", "null_delta", "cdr_delta", "n_contacts"):
        values = [r[key] for r in records if r[key] is not None]
        out[key] = float(np.mean(values)) if values else None
    out["ce_gain"] = (out["base_ce"] - out["ce"]) if out["base_ce"] is not None else None
    out["ce_perm"] = float(np.mean([r["ce_perm"] for r in records]))
    out["identity_gain"] = float(np.mean([r["ce_perm"] - r["ce"] for r in records]))
    out["identity_gain_ci"] = boot_ci(
        [r["ce_perm"] - r["ce"] for r in records], clusters)
    out["null_gain"] = float(np.mean([r["ce_null"] - r["ce"] for r in records]))
    out["null_gain_ci"] = boot_ci(
        [r["ce_null"] - r["ce"] for r in records], clusters)
    valid = [r for r in records if r["swap_delta"] is not None]
    out["n_valid_swap"] = len(valid)
    out["swap_sign_acc"] = float(np.mean([r["swap_delta"] > 0 for r in valid])) if valid else None
    out["swap_sign_acc_ci"] = boot_ci(
        [1.0 if r["swap_delta"] > 0 else 0.0 for r in valid],
        [c for r, c in zip(records, clusters) if r["swap_delta"] is not None])
    out["perm_sign_acc"] = float(np.mean([r["perm_delta"] > 0 for r in records]))
    out["cdr_sign_acc"] = float(np.mean([r["cdr_delta"] > 0 for r in records]))
    out["swap_delta_ci"] = boot_ci([r["swap_delta"] for r in valid],
                                   [c for r, c in zip(records, clusters)
                                    if r["swap_delta"] is not None])
    out["perm_delta_ci"] = boot_ci([r["perm_delta"] for r in records], clusters)
    out["ce_gain_ci"] = boot_ci([r["base_ce"] - r["ce"] for r in records], clusters)
    auprc = [r["contact_auprc"] for r in records if r["contact_auprc"] is not None]
    auroc = [r["contact_auroc"] for r in records if r["contact_auroc"] is not None]
    out["contact_auprc"] = float(np.mean(auprc)) if auprc else None
    out["contact_auroc"] = float(np.mean(auroc)) if auroc else None
    labels = np.concatenate([r["_contacts"] for r in records])
    scores = np.concatenate([r["_scores"] for r in records])
    out["pooled_prevalence"] = float(labels.mean())
    top10 = []
    for r in records:
        size = r["n_h3"] * r["n_ag"]
        if size < 10:
            continue
        order = np.argsort(r["_scores"])[-10:]
        top10.append(float(r["_contacts"][order].mean()))
    out["map_precision_at_10"] = float(np.mean(top10)) if top10 else None
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="data/antigen_swap_v1/adapter.pt")
    parser.add_argument("--index", default="data/antigen_swap_v1/features/index.json")
    parser.add_argument("--manifest", default="data/antigen_swap_v1/manifest.json")
    parser.add_argument("--out", default="data/antigen_swap_v1/eval.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dump-records", default="")
    args = parser.parse_args()

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261112)
    model, payload = load_adapter(Path(args.adapter), device)
    items = load_items(Path(args.index))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cluster_of = {entry["id"]: entry["antigen_cluster"] for entry in manifest}

    records = per_record(model, items, device)
    report = {"checkpoint_epoch": payload.get("epoch"),
              "checkpoint_val": payload.get("val"),
              "splits": {}}
    for split in ("train", "val", "test"):
        subset = [r for r in records if r["split"] == split]
        if not subset:
            continue
        clusters = [cluster_of.get(r["id"], r["id"]) for r in subset]
        report["splits"][split] = summarize(subset, clusters)

    # contact-dependence of the swap signal on the test split
    test = [r for r in records if r["split"] == "test"]
    if len(test) > 5:
        test = [r for r in test if r["swap_delta"] is not None]
        x = np.array([r["n_contacts"] for r in test])
        y = np.array([r["swap_delta"] for r in test])
        report["test_swap_delta_vs_contacts_pearson"] = float(np.corrcoef(x, y)[0, 1])
        report["test_swap_delta_vs_contacts_spearman"] = float(
            np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.dump_records:
        slim = [{k: v for k, v in record.items() if not k.startswith("_")}
                for record in records]
        Path(args.dump_records).write_text(
            json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

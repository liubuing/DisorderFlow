#!/usr/bin/env python
"""Train the ASCA antigen adapter on frozen-ProteinMPNN features.

Losses:
  L = CE(native H3)
    + lambda_contact * BCE(H3-antigen contacts)
    + lambda_antigen * hinge(margin - (CE_swap_antigen - CE_correct))
    + lambda_cdr     * hinge(margin - (CE_swap_cdr     - CE_correct))

The antigen-swap term is the core signal: the same native H3 must be more
likely under the correct antigen than under a donor antigen threaded onto the
same backbone.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.antigen_adapter import AntigenAdapter  # noqa: E402


def load_items(index_path: Path, limit: int = 0, max_donors: int = 0):
    index = json.loads(index_path.read_text(encoding="utf-8"))
    items = []
    for entry in index:
        path = index_path.parent / entry["npz"]
        if not path.is_file():
            continue
        data = np.load(path)
        swaps = [torch.tensor(data["ag_swap_aa"], dtype=torch.long)]
        for index in range(2, 8):
            key = f"ag_swap_aa_{index}"
            if key in data.files:
                swaps.append(torch.tensor(data[key], dtype=torch.long))
        items.append({
            "id": entry["id"], "split": entry["split"],
            "base_logits": torch.tensor(data["base_logits"], dtype=torch.float32),
            "distance": torch.tensor(data["distance"], dtype=torch.float32),
            "contacts": torch.tensor(data["contacts"], dtype=torch.float32),
            "ag_aa": torch.tensor(data["ag_aa"], dtype=torch.long),
            "ag_swaps": swaps,
            "cdr_swap_aa": torch.tensor(data["cdr_swap_aa"], dtype=torch.long),
            "native_aa": torch.tensor(data["native_aa"], dtype=torch.long),
        })
    if max_donors:
        for item in items:
            item["ag_swaps"] = item["ag_swaps"][:max_donors]
    if limit:
        items = items[:limit]
    return items


def add_permuted_donors(items, k):
    """Append composition-matched hard negatives: permuted native antigen.

    These negatives keep the exact antigen composition and backbone geometry
    but scramble which residue sits at which position, so they cannot be
    solved by a composition shortcut.
    """
    for item in items:
        g = torch.Generator().manual_seed(zlib.crc32(item["id"].encode()) & 0xFFFFFFFF)
        for _ in range(k):
            item["ag_swaps"].append(
                item["ag_aa"][torch.randperm(item["ag_aa"].numel(), generator=g)])


def collate(batch):
    batch_size = len(batch)
    n_h3 = max(item["base_logits"].shape[0] for item in batch)
    n_ag = max(item["ag_aa"].shape[0] for item in batch)
    n_swap = max(len(item["ag_swaps"]) for item in batch)
    out = {
        "base_logits": torch.zeros(batch_size, n_h3, 20),
        "distance": torch.full((batch_size, n_h3, n_ag), 100.0),
        "contacts": torch.zeros(batch_size, n_h3, n_ag),
        "ag_aa": torch.zeros(batch_size, n_ag, dtype=torch.long),
        "ag_swaps": torch.zeros(batch_size, n_swap, n_ag, dtype=torch.long),
        "swap_mask": torch.zeros(batch_size, n_swap, dtype=torch.bool),
        "cdr_swap_aa": torch.full((batch_size, n_h3), -100, dtype=torch.long),
        "native_aa": torch.full((batch_size, n_h3), -100, dtype=torch.long),
        "mask_h3": torch.zeros(batch_size, n_h3, dtype=torch.bool),
        "mask_ag": torch.zeros(batch_size, n_ag, dtype=torch.bool),
    }
    for row, item in enumerate(batch):
        n = item["base_logits"].shape[0]
        m = item["ag_aa"].shape[0]
        out["base_logits"][row, :n] = item["base_logits"]
        out["distance"][row, :n, :m] = item["distance"]
        out["contacts"][row, :n, :m] = item["contacts"]
        out["ag_aa"][row, :m] = item["ag_aa"]
        for index, donor in enumerate(item["ag_swaps"]):
            out["ag_swaps"][row, index, :m] = donor
            out["swap_mask"][row, index] = True
        out["cdr_swap_aa"][row, :n] = item["cdr_swap_aa"]
        out["native_aa"][row, :n] = item["native_aa"]
        out["mask_h3"][row, :n] = True
        out["mask_ag"][row, :m] = True
    return out


def move(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def masked_ce(logits, labels, mask):
    """Per-record mean CE over the H3 positions of each record."""
    per_position = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
        reduction="none").view(labels.shape)
    return (per_position * mask).sum(1) / mask.sum(1).clamp(min=1)


def valid_swap(batch):
    """[B, K] mask: donor exists and actually changes the antigen sequence."""
    if "ag_swaps" not in batch:
        return None
    changed = (batch["ag_swaps"] != batch["ag_aa"][:, None, :]) & batch["mask_ag"][:, None, :]
    return changed.any(2) & batch["swap_mask"]


def metrics(model, batch, args, include_base=True):
    batch = move(batch, next(model.parameters()).device)
    with torch.no_grad():
        logits, contact_logits, _ = model(
            batch["base_logits"], batch["distance"], batch["ag_aa"],
            batch["mask_h3"], batch["mask_ag"])
        mask = batch["mask_h3"]
        native = batch["native_aa"]
        ce = F.cross_entropy(logits[mask], native[mask]).item()
        ce_cdr = F.cross_entropy(logits[mask], batch["cdr_swap_aa"][mask]).item()
        acc = (logits[mask].argmax(-1) == native[mask]).float().mean().item()
        valid = valid_swap(batch)
        ce_vec = masked_ce(logits, native, mask)
        ce_swaps = []
        for index in range(batch["ag_swaps"].shape[1]):
            logits_swap, _, _ = model(
                batch["base_logits"], batch["distance"], batch["ag_swaps"][:, index],
                batch["mask_h3"], batch["mask_ag"])
            ce_swaps.append(masked_ce(logits_swap, native, mask))
        ce_swap_mat = torch.stack(ce_swaps, dim=1)
        diff = ce_swap_mat - ce_vec[:, None]
        antigen_delta = diff[valid].mean().item() if valid.any() else None
        swap_sign = (diff[valid] > 0).float().mean().item() if valid.any() else None
        contact_mask = mask[:, :, None] & batch["mask_ag"][:, None, :]
        labels = batch["contacts"][contact_mask].cpu().numpy()
        scores = torch.sigmoid(contact_logits)[contact_mask].cpu().numpy()
        auprc = (average_precision_score(labels, scores)
                 if labels.sum() > 0 and labels.sum() < len(labels) else None)
        result = {"ce": ce, "ce_swap": ce_swap_mat[valid].mean().item() if valid.any() else None,
                  "ce_cdr": ce_cdr, "acc": acc, "contact_auprc": auprc,
                  "antigen_delta": antigen_delta, "swap_sign": swap_sign,
                  "cdr_delta": ce_cdr - ce,
                  "n_valid_swap": int(valid.sum()), "n_total": int(valid.numel())}
        if include_base:
            base = batch["base_logits"]
            base_ce = F.cross_entropy(base[mask], native[mask]).item()
            base_acc = (base[mask].argmax(-1) == native[mask]).float().mean().item()
            result["base_ce"] = base_ce
            result["base_acc"] = base_acc
        return result


def run_epoch(model, items, batch_size, optimizer=None, margin=0.05,
              lambda_antigen=0.3, lambda_cdr=0.05):
    model.train(optimizer is not None)
    order = torch.randperm(len(items)).tolist() if optimizer else list(range(len(items)))
    totals = {}
    count = 0
    for start in range(0, len(order), batch_size):
        batch = collate([items[i] for i in order[start:start + batch_size]])
        batch = move(batch, next(model.parameters()).device)
        logits, contact_logits, _ = model(
            batch["base_logits"], batch["distance"], batch["ag_aa"],
            batch["mask_h3"], batch["mask_ag"])
        mask = batch["mask_h3"]
        native = batch["native_aa"]
        ce_vec = masked_ce(logits, native, mask)
        ce = ce_vec.mean()
        ce_swaps = []
        for index in range(batch["ag_swaps"].shape[1]):
            logits_swap, _, _ = model(
                batch["base_logits"], batch["distance"], batch["ag_swaps"][:, index],
                batch["mask_h3"], batch["mask_ag"])
            ce_swaps.append(masked_ce(logits_swap, native, mask))
        ce_swap_mat = torch.stack(ce_swaps, dim=1)
        valid = valid_swap(batch)
        diff = ce_swap_mat - ce_vec[:, None]
        ce_swap = diff[valid].mean() if valid.any() else ce_vec.mean()
        ce_cdr = F.cross_entropy(logits[mask], batch["cdr_swap_aa"][mask])
        contact_mask = mask[:, :, None] & batch["mask_ag"][:, None, :]
        if contact_mask.any():
            contact_loss = F.binary_cross_entropy_with_logits(
                contact_logits[contact_mask], batch["contacts"][contact_mask],
                pos_weight=torch.tensor(5.0, device=contact_logits.device))
        else:
            contact_loss = torch.tensor(0.0, device=logits.device)
        if valid.any():
            loss_antigen = F.relu(margin - diff)[valid].mean()
        else:
            loss_antigen = torch.tensor(0.0, device=logits.device)
        loss_cdr = F.relu(0.5 - (ce_cdr - ce))
        loss = (ce + 0.2 * contact_loss + lambda_antigen * loss_antigen
                + lambda_cdr * loss_cdr)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        values = {"loss": loss.item(), "ce": ce.item(), "contact": contact_loss.item(),
                  "antigen": loss_antigen.item(), "cdr": loss_cdr.item(),
                  "swap_delta": ce_swap.item() if hasattr(ce_swap, "item") else float(ce_swap)}
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + value
        count += 1
    return {key: value / max(1, count) for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="data/antigen_swap_v1/features/index.json")
    parser.add_argument("--out", default="data/antigen_swap_v1/adapter.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--lambda-antigen", type=float, default=0.3)
    parser.add_argument("--margin-antigen", type=float, default=0.05)
    parser.add_argument("--select", choices=("ce", "combined"), default="combined")
    parser.add_argument("--max-donors", type=int, default=0)
    parser.add_argument("--permuted-donors", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-antigen", action="store_true",
                        help="ablation: zero the antigen context (sequence-only correction)")
    args = parser.parse_args()
    items = load_items(Path(args.index), args.limit, args.max_donors)
    if args.permuted_donors:
        add_permuted_donors(items, args.permuted_donors)
    train = [item for item in items if item["split"] == "train"]
    val = [item for item in items if item["split"] == "val"]
    print(f"train {len(train)} val {len(val)}")
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AntigenAdapter(args.dim, args.heads, dropout=args.dropout,
                           use_antigen=not args.no_antigen).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    best = -float("inf")
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_stats = run_epoch(
            model, train, args.batch_size, optimizer,
            margin=args.margin_antigen, lambda_antigen=args.lambda_antigen)
        val_stats = metrics(model, collate(val), args) if val else {}
        if args.select == "ce":
            score = -val_stats.get("ce", train_stats["ce"])
            improved = score > best
        else:
            ce_gain = (val_stats.get("base_ce", 0.0) - val_stats.get("ce", 0.0))
            swap_delta = max(0.0, val_stats.get("antigen_delta") or 0.0)
            score = ce_gain + 2.0 * swap_delta
            improved = score > best
        history.append({"epoch": epoch, "train": train_stats, "val": val_stats,
                        "score": score})
        print(f"epoch {epoch:02d} score {score:.4f} train {train_stats} "
              f"val {val_stats}", flush=True)
        torch.save({"model": model.state_dict(), "args": vars(args),
                    "epoch": epoch, "val": val_stats},
                   str(args.out).replace(".pt", "_last.pt"))
        if improved:
            best = score
            stale = 0
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "epoch": epoch, "val": val_stats}, args.out)
        else:
            stale += 1
            if stale >= args.patience:
                print("early stop")
                break
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    (Path(args.out).parent / "train_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8")
    print(f"best score {best:.4f}; checkpoint {args.out}")


if __name__ == "__main__":
    main()

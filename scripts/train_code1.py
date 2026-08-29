"""
Train "code 1" — the GraphVAE + GeometryPredictor — on a single BHK group.

This trains the two models defined in core/ml_models.py on the segregated
dataset (default: group_1bhk.jsonl) and writes checkpoints to models/ in the
exact format the loader expects:  {"state_dict": ..., "classes": ALL_CLASSES}.

Each dataset record is one floor plan:
  - node features  = one-hot of room class            (N x C)
  - adjacency      = wall-sharing matrix              (N x N)
  - geometry tgt   = [nx, ny, nw, nh] per room        (N x 4)  in 0..1

GraphVAE is trained to reconstruct node classes + adjacency (graph prior).
GeometryPredictor is trained (supervised) to predict each room's box.

Usage:
    python scripts/train_code1.py --group 1bhk --epochs 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ml_models import GraphVAE, GeometryPredictor          # noqa: E402

DATA_DIR = ROOT / "data" / "floorplans"
MODELS_DIR = ROOT / "models"


def load_group(group: str):
    path = DATA_DIR / f"group_{group}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found — run generate/segregate first.")
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_classes(records):
    classes = []
    seen = set()
    for rec in records:
        for r in rec["rooms"]:
            if r["name"] not in seen:
                seen.add(r["name"])
                classes.append(r["name"])
    return sorted(classes)


def record_to_tensors(rec, cls_index, device):
    rooms = rec["rooms"]
    n = len(rooms)
    c = len(cls_index)
    x = torch.zeros(n, c, device=device)
    geo = torch.zeros(n, 4, device=device)
    for i, r in enumerate(rooms):
        x[i, cls_index[r["name"]]] = 1.0
        geo[i] = torch.tensor([r["nx"], r["ny"], r["nw"], r["nh"]], device=device)
    adj = torch.tensor(rec["adjacency"], dtype=torch.float32, device=device)
    return x, adj, geo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="1bhk",
                    help="dataset group suffix: 1bhk | 2bhk | 3bhk | 4bhk")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=0.01, help="KL weight")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    records = load_group(args.group)
    classes = build_classes(records)
    cls_index = {c: i for i, c in enumerate(classes)}
    num_classes = len(classes)
    print(f"Group {args.group}: {len(records)} plans, {num_classes} room classes")

    samples = [record_to_tensors(r, cls_index, device) for r in records]

    gcn = GraphVAE(num_classes).to(device)
    geo = GeometryPredictor(num_classes).to(device)
    opt = torch.optim.Adam(list(gcn.parameters()) + list(geo.parameters()), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        gcn.train()
        geo.train()
        total_v, total_g = 0.0, 0.0
        for x, adj, geo_tgt in samples:
            opt.zero_grad()

            node_logits, edge_logits, mu, log_var = gcn(x, adj)
            recon_node = F.cross_entropy(node_logits, x.argmax(1))
            recon_edge = F.binary_cross_entropy_with_logits(edge_logits, adj)
            kld = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
            vae_loss = recon_node + recon_edge + args.beta * kld

            geo_pred = geo(x, adj)
            geo_loss = F.mse_loss(geo_pred, geo_tgt)

            loss = vae_loss + geo_loss
            loss.backward()
            opt.step()

            total_v += vae_loss.item()
            total_g += geo_loss.item()

        if epoch % 20 == 0 or epoch == 1:
            n = len(samples)
            print(f"epoch {epoch:4d}  vae={total_v / n:.4f}  geo={total_g / n:.4f}")

    out_dir = MODELS_DIR / f"code1_{args.group}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": gcn.state_dict(), "classes": classes},
               out_dir / "graph_vae.pth")
    torch.save({"state_dict": geo.state_dict(), "classes": classes},
               out_dir / "geometry_predictor.pth")
    print(f"Saved models -> {out_dir} (classes={num_classes})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import os
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from programl_dataset import (
    build_features,
    extract_reachability,
    extract_root_flags,
    list_pairs,
    load_features,
    load_program_graph,
    split_pairs,
)


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        typed_adjs: Optional[Dict[int, torch.Tensor]] = None,
        edge_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.lin(x)
        if typed_adjs is None:
            return torch.sparse.mm(adj, x)

        out = torch.zeros_like(x)
        for flow, flow_adj in typed_adjs.items():
            scale = edge_scales[flow] if edge_scales is not None else 1.0
            out = out + scale * torch.sparse.mm(flow_adj, x)
        return out


class GCN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int,
        dropout: float,
        num_layers: int,
        use_edge_type: bool,
        num_flows: int = 3,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        dims = [in_dim]
        if num_layers == 1:
            dims.append(1)
        else:
            dims.extend([hidden] * (num_layers - 1))
            dims.append(1)

        self.layers = nn.ModuleList(
            [GCNLayer(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self.dropout = dropout
        self.use_edge_type = use_edge_type
        self.edge_scales = nn.Parameter(torch.ones(num_flows)) if use_edge_type else None

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        typed_adjs: Optional[Dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(
                x,
                adj,
                typed_adjs=typed_adjs if self.use_edge_type else None,
                edge_scales=self.edge_scales,
            )
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x.view(-1)


def normalize_adj(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    rows = edge_index[0].tolist()
    cols = edge_index[1].tolist()
    for i in range(num_nodes):
        rows.append(i)
        cols.append(i)

    indices = torch.tensor([rows, cols], dtype=torch.long)
    values = torch.ones(len(rows), dtype=torch.float32)
    adj = torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes)).coalesce()

    deg = torch.sparse.sum(adj, dim=1).to_dense()
    deg_inv_sqrt = torch.pow(deg, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0

    row, col = adj.indices()
    val = adj.values() * deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return torch.sparse_coo_tensor(adj.indices(), val, adj.shape).coalesce()


def build_edge_indices_by_flow(edges, n_nodes: int, add_reverse: bool):
    base_rows, base_cols = [], []
    flow_rows = {0: [], 1: [], 2: []}
    flow_cols = {0: [], 1: [], 2: []}

    for e in edges:
        if e.source < 0 or e.target < 0 or e.source >= n_nodes or e.target >= n_nodes:
            continue
        flow = int(e.flow)
        if flow not in flow_rows:
            continue

        base_rows.append(e.source)
        base_cols.append(e.target)
        flow_rows[flow].append(e.source)
        flow_cols[flow].append(e.target)

        if add_reverse:
            base_rows.append(e.target)
            base_cols.append(e.source)
            flow_rows[flow].append(e.target)
            flow_cols[flow].append(e.source)

    base = torch.tensor([base_rows, base_cols], dtype=torch.long)
    flow_indices = {
        flow: torch.tensor([flow_rows[flow], flow_cols[flow]], dtype=torch.long)
        for flow in flow_rows
    }
    return base, flow_indices


def compute_class_weight(labels: List[torch.Tensor]) -> torch.Tensor:
    if not labels:
        return torch.tensor(1.0)
    y = torch.cat(labels)
    pos = y.sum().item()
    neg = y.numel() - pos
    return torch.tensor(neg / max(1.0, pos))


def metrics(logits: torch.Tensor, y: torch.Tensor):
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).float()
    acc = (preds == y).float().mean().item()

    tp = ((preds == 1) & (y == 1)).sum().item()
    fp = ((preds == 1) & (y == 0)).sum().item()
    fn = ((preds == 0) & (y == 1)).sum().item()
    tn = ((preds == 0) & (y == 0)).sum().item()

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    bal = 0.5 * (recall + (tn / max(1, tn + fp)))
    iou = tp / max(1, tp + fp + fn)
    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "bal": bal,
    }


def load_graph_pair(
    graph_path: str,
    label_path: str,
    token_dim: int,
    reverse_edges: bool,
    include_root: bool,
    include_text: bool,
    use_edge_type: bool,
    random_root: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[int, torch.Tensor]], torch.Tensor]:
    g = load_program_graph(graph_path)
    f = load_features(label_path)
    y_list = extract_reachability(f)
    if not y_list or len(y_list) != len(g.node):
        raise ValueError(f"Label mismatch for {os.path.basename(graph_path)}")

    root_flags = extract_root_flags(f)
    if random_root:
        root_flags = [0] * len(g.node)
        if root_flags:
            root_flags[random.randrange(len(root_flags))] = 1

    x = build_features(
        g.node,
        token_dim=token_dim,
        include_text=include_text,
        root_flags=root_flags,
        include_root=include_root,
    )

    edge_index, flow_edge_indices = build_edge_indices_by_flow(
        g.edge, len(g.node), reverse_edges
    )
    adj = normalize_adj(edge_index, len(g.node))

    typed_adjs = None
    if use_edge_type:
        typed_adjs = {
            flow: normalize_adj(flow_edge_indices[flow], len(g.node))
            for flow in flow_edge_indices
        }

    y = torch.tensor(y_list, dtype=torch.float32)
    return x, adj, typed_adjs, y


def eval_split(
    model,
    pairs,
    token_dim,
    reverse_edges,
    include_root,
    include_text,
    use_edge_type,
    random_root,
):
    if not pairs:
        return {
            "acc": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "iou": 0.0,
            "bal": 0.0,
        }

    model.eval()
    all_metrics = []
    with torch.no_grad():
        for gp, lp in pairs:
            x, adj, typed_adjs, y = load_graph_pair(
                gp,
                lp,
                token_dim,
                reverse_edges,
                include_root=include_root,
                include_text=include_text,
                use_edge_type=use_edge_type,
                random_root=random_root,
            )
            logits = model(x, adj, typed_adjs)
            all_metrics.append(metrics(logits, y))

    keys = all_metrics[0].keys()
    return {k: sum(m[k] for m in all_metrics) / len(all_metrics) for k in keys}


def train_once(args, train_pairs, val_pairs, test_pairs):
    include_text = not args.node_type_only
    include_root = (not args.no_root) and (not args.node_type_only)
    use_edge_type = (not args.no_edge_type) and (not args.node_type_only)

    train_labels = []
    for gp, lp in train_pairs:
        g = load_program_graph(gp)
        f = load_features(lp)
        y_list = extract_reachability(f)
        if y_list and len(y_list) == len(g.node):
            train_labels.append(torch.tensor(y_list, dtype=torch.float32))
    pos_weight = compute_class_weight(train_labels)

    sample_g, sample_l = train_pairs[0]
    x0, _, _, _ = load_graph_pair(
        sample_g,
        sample_l,
        args.token_dim,
        args.reverse_edges,
        include_root=include_root,
        include_text=include_text,
        use_edge_type=use_edge_type,
    )

    model = GCN(
        x0.shape[1],
        args.hidden,
        args.dropout,
        num_layers=args.num_layers,
        use_edge_type=use_edge_type,
    )
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_pairs)
        for gp, lp in train_pairs:
            x, adj, typed_adjs, y = load_graph_pair(
                gp,
                lp,
                args.token_dim,
                args.reverse_edges,
                include_root=include_root,
                include_text=include_text,
                use_edge_type=use_edge_type,
            )
            opt.zero_grad()
            logits = model(x, adj, typed_adjs)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            tr = eval_split(
                model,
                train_pairs,
                args.token_dim,
                args.reverse_edges,
                include_root=include_root,
                include_text=include_text,
                use_edge_type=use_edge_type,
                random_root=False,
            )
            va = eval_split(
                model,
                val_pairs,
                args.token_dim,
                args.reverse_edges,
                include_root=include_root,
                include_text=include_text,
                use_edge_type=use_edge_type,
                random_root=False,
            )
            te = eval_split(
                model,
                test_pairs,
                args.token_dim,
                args.reverse_edges,
                include_root=include_root,
                include_text=include_text,
                use_edge_type=use_edge_type,
                random_root=args.eval_random_root,
            )
            print(
                f"epoch {epoch:03d} | "
                f"train iou {tr['iou']:.3f} f1 {tr['f1']:.3f} p {tr['precision']:.3f} r {tr['recall']:.3f} | "
                f"val iou {va['iou']:.3f} f1 {va['f1']:.3f} p {va['precision']:.3f} r {va['recall']:.3f} | "
                f"test iou {te['iou']:.3f} f1 {te['f1']:.3f} p {te['precision']:.3f} r {te['recall']:.3f}"
            )

    return eval_split(
        model,
        test_pairs,
        args.token_dim,
        args.reverse_edges,
        include_root=include_root,
        include_text=include_text,
        use_edge_type=use_edge_type,
        random_root=args.eval_random_root,
    )


def run_ablations(args, train_pairs, val_pairs, test_pairs):
    configs = [
        (
            "Full (node+root+edge, 2-layer)",
            {
                "node_type_only": False,
                "no_root": False,
                "no_edge_type": False,
                "num_layers": 2,
                "eval_random_root": False,
            },
        ),
        (
            "No root embedding",
            {
                "node_type_only": False,
                "no_root": True,
                "no_edge_type": False,
                "num_layers": 2,
                "eval_random_root": False,
            },
        ),
        (
            "No edge-type embedding",
            {
                "node_type_only": False,
                "no_root": False,
                "no_edge_type": True,
                "num_layers": 2,
                "eval_random_root": False,
            },
        ),
        (
            "Node-type only",
            {
                "node_type_only": True,
                "no_root": True,
                "no_edge_type": True,
                "num_layers": 2,
                "eval_random_root": False,
            },
        ),
        (
            "1-layer",
            {
                "node_type_only": False,
                "no_root": False,
                "no_edge_type": False,
                "num_layers": 1,
                "eval_random_root": False,
            },
        ),
        (
            "3-layer",
            {
                "node_type_only": False,
                "no_root": False,
                "no_edge_type": False,
                "num_layers": 3,
                "eval_random_root": False,
            },
        ),
    ]

    if args.include_random_root_ablation:
        configs.append(
            (
                "Random root (eval)",
                {
                    "node_type_only": False,
                    "no_root": False,
                    "no_edge_type": False,
                    "num_layers": 2,
                    "eval_random_root": True,
                },
            )
        )

    results = []
    for name, override in configs:
        print(f"\n== Ablation: {name} ==")
        exp_args = argparse.Namespace(**vars(args))
        for k, v in override.items():
            setattr(exp_args, k, v)
        random.seed(exp_args.seed)
        torch.manual_seed(exp_args.seed)
        test_metrics = train_once(exp_args, train_pairs[:], val_pairs[:], test_pairs[:])
        results.append((name, test_metrics))

    print("\nAblation table (macro-average across test graphs)")
    print("| Ablation | IoU | F1 | Prec | Rec |")
    print("|---|---:|---:|---:|---:|")
    for name, m in results:
        print(
            f"| {name} | {m['iou']:.3f} | {m['f1']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} |"
        )

    full = next((m for n, m in results if n.startswith("Full")), None)
    if full is not None:
        sorted_drops = []
        for name, m in results:
            if name.startswith("Full"):
                continue
            sorted_drops.append((name, full["f1"] - m["f1"]))
        sorted_drops.sort(key=lambda x: x[1], reverse=True)
        strongest = sorted_drops[0][0] if sorted_drops else "n/a"
        print("\nInterpretation:")
        print(
            "The largest F1 drop is from "
            f"'{strongest}', indicating it contributes most to reachability performance in this setup."
        )


def main():
    ap = argparse.ArgumentParser(description="Basic GCN for ProGraML reachability labels")
    ap.add_argument("--graphs", default="data/dataflow/graphs")
    ap.add_argument("--labels", default="data/dataflow/labels/reachability")
    ap.add_argument("--max-graphs", type=int, default=200)
    ap.add_argument("--token-dim", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--reverse-edges", action="store_true")
    ap.add_argument("--no-root", action="store_true")
    ap.add_argument("--no-edge-type", action="store_true")
    ap.add_argument("--node-type-only", action="store_true")
    ap.add_argument("--eval-random-root", action="store_true")
    ap.add_argument("--run-ablations", action="store_true")
    ap.add_argument("--include-random-root-ablation", action="store_true")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    pairs = list_pairs(args.graphs, args.labels, limit=args.max_graphs)
    if not pairs:
        raise SystemExit("No graph/label pairs found. Check paths.")

    train_pairs, val_pairs, test_pairs = split_pairs(
        pairs, args.train_frac, args.val_frac, args.seed
    )

    if args.run_ablations:
        run_ablations(args, train_pairs, val_pairs, test_pairs)
    else:
        train_once(args, train_pairs, val_pairs, test_pairs)


if __name__ == "__main__":
    main()

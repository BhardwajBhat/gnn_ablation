#!/usr/bin/env python3
import glob
import math
import os
import random
import re
from typing import Dict, List, Optional, Tuple

import torch


def ensure_proto():
    try:
        from proto import programl_pb2 as _pb  # noqa: F401
        return
    except Exception:
        pass

    import subprocess
    import sys

    subprocess.check_call([sys.executable, "bootstrap_proto.py"])


ensure_proto()

from proto import programl_pb2 as pb  # noqa: E402


KIND_ORDER = ["INSTRUCTION", "VARIABLE", "CONSTANT"]


def tokenize(s: str) -> List[str]:
    if not s:
        return []
    return re.findall(r"[A-Za-z_][A-Za-z_0-9]*|\d+", s)


def load_program_graph(path: str) -> pb.ProgramGraph:
    msg = pb.ProgramGraph()
    with open(path, "rb") as f:
        msg.ParseFromString(f.read())
    return msg


def load_features(path: str) -> pb.ProgramGraphFeaturesList:
    msg = pb.ProgramGraphFeaturesList()
    with open(path, "rb") as f:
        msg.ParseFromString(f.read())
    return msg


def find_reachability_key(flist: pb.ProgramGraphFeaturesList) -> str:
    if not flist.graph:
        return ""
    g = flist.graph[0]
    if not g.node_features:
        return ""
    keys = list(g.node_features.feature_list.keys())
    for k in keys:
        if "reach" in k:
            return k
    return keys[0] if keys else ""


def find_root_key(flist: pb.ProgramGraphFeaturesList) -> str:
    if not flist.graph:
        return ""
    g = flist.graph[0]
    if not g.node_features:
        return ""
    keys = list(g.node_features.feature_list.keys())
    for k in keys:
        if "root" in k:
            return k
    return ""


def extract_reachability(
    flist: pb.ProgramGraphFeaturesList, key: Optional[str] = None
) -> List[int]:
    if not flist.graph:
        return []
    g = flist.graph[0]
    if not g.node_features:
        return []
    if key is None:
        key = find_reachability_key(flist)
    if not key:
        return []
    if key not in g.node_features.feature_list:
        return []

    feats = g.node_features.feature_list[key].feature
    labels = []
    for feat in feats:
        if feat.HasField("int64_list") and feat.int64_list.value:
            labels.append(int(feat.int64_list.value[0]))
        elif feat.HasField("float_list") and feat.float_list.value:
            labels.append(1 if feat.float_list.value[0] > 0 else 0)
        else:
            labels.append(0)
    return labels


def extract_root_flags(
    flist: pb.ProgramGraphFeaturesList, key: Optional[str] = None
) -> List[int]:
    if not flist.graph:
        return []
    g = flist.graph[0]
    if not g.node_features:
        return []
    if key is None:
        key = find_root_key(flist)
    if not key:
        return []
    if key not in g.node_features.feature_list:
        return []

    feats = g.node_features.feature_list[key].feature
    roots = []
    for feat in feats:
        if feat.HasField("int64_list") and feat.int64_list.value:
            roots.append(1 if int(feat.int64_list.value[0]) > 0 else 0)
        elif feat.HasField("float_list") and feat.float_list.value:
            roots.append(1 if feat.float_list.value[0] > 0 else 0)
        else:
            roots.append(0)
    return roots


def build_features(
    nodes: List[pb.Node],
    token_dim: int,
    include_text: bool = True,
    root_flags: Optional[List[int]] = None,
    include_root: bool = False,
) -> torch.Tensor:
    kind_to_idx = {k: i for i, k in enumerate(KIND_ORDER)}
    feats = []
    for n in nodes:
        kind_vec = [0.0] * len(KIND_ORDER)
        k = pb.Node.Type.Name(n.type)
        if k in kind_to_idx:
            kind_vec[kind_to_idx[k]] = 1.0

        row = kind_vec[:]
        if include_text:
            text = n.text or ""
            text_len = min(len(text), 64) / 64.0

            token_vec = [0.0] * token_dim
            for t in tokenize(text):
                h = (hash(t) % token_dim + token_dim) % token_dim
                token_vec[h] += 1.0
            norm = math.sqrt(sum(v * v for v in token_vec)) or 1.0
            token_vec = [v / norm for v in token_vec]
            row.extend([text_len] + token_vec)

        feats.append(row)

    if include_root:
        roots = root_flags if root_flags and len(root_flags) == len(nodes) else [0] * len(nodes)
        for i in range(len(feats)):
            feats[i].append(float(roots[i]))

    return torch.tensor(feats, dtype=torch.float32)


def build_edge_index(edges: List[pb.Edge], n_nodes: int, add_reverse: bool) -> torch.Tensor:
    rows = []
    cols = []
    for e in edges:
        if e.source < 0 or e.target < 0 or e.source >= n_nodes or e.target >= n_nodes:
            continue
        rows.append(e.source)
        cols.append(e.target)
        if add_reverse:
            rows.append(e.target)
            cols.append(e.source)
    return torch.tensor([rows, cols], dtype=torch.long)


def list_pairs(graph_dir: str, label_dir: str, limit: Optional[int] = None) -> List[Tuple[str, str]]:
    graph_files = sorted(glob.glob(os.path.join(graph_dir, "*.ProgramGraph.pb")))
    pairs = []
    for g in graph_files:
        base = os.path.basename(g).replace(".ProgramGraph.pb", "")
        l = os.path.join(label_dir, f"{base}.ProgramGraphFeaturesList.pb")
        if os.path.exists(l):
            pairs.append((g, l))
        if limit and len(pairs) >= limit:
            break
    return pairs


def split_pairs(pairs: List[Tuple[str, str]], train_frac: float, val_frac: float, seed: int):
    idx = list(range(len(pairs)))
    random.Random(seed).shuffle(idx)
    n_train = max(1, int(len(pairs) * train_frac))
    n_val = max(1, int(len(pairs) * val_frac))
    train = [pairs[i] for i in idx[:n_train]]
    val = [pairs[i] for i in idx[n_train : n_train + n_val]]
    test = [pairs[i] for i in idx[n_train + n_val :]]
    return train, val, test

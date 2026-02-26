#!/usr/bin/env python3
import argparse
import json
import os
from typing import Optional

import networkx as nx
from networkx.readwrite import json_graph

try:
    import programl as pg
except Exception as e:
    raise SystemExit(
        "ProGraML is required. Install programl then retry.\n"
        f"Import error: {e}"
    )


def load_graph(path: str, llvm_version: str, lang: Optional[str]):
    ext = os.path.splitext(path)[1].lower()
    if lang:
        ext = lang.lower()

    with open(path, "r", encoding="utf-8") as f:
        source = f.read()

    if ext in (".ll", "llvm"):
        return pg.from_llvm_ir(source, version=llvm_version)
    if ext in (".c", ".cc", ".cpp", "c", "cpp"):
        # from_cpp supports both C and C++ source strings
        return pg.from_cpp(source)

    raise SystemExit(f"Unsupported input type: {path}")


def main():
    ap = argparse.ArgumentParser(description="Export ProGraML graphs")
    ap.add_argument("input", help="Input source (.c/.cpp) or LLVM IR (.ll)")
    ap.add_argument(
        "--llvm-version",
        default="10.0.0",
        help="LLVM version for LLVM IR parsing (default: 10.0.0)",
    )
    ap.add_argument(
        "--lang",
        default="",
        help="Force input type: c, cpp, or llvm",
    )
    ap.add_argument(
        "--out",
        default="graph.data",
        help="Output ProGraML graph file (.data)",
    )
    ap.add_argument(
        "--json",
        default="graph.json",
        help="Output JSON (NetworkX node-link format)",
    )
    args = ap.parse_args()

    g = load_graph(args.input, args.llvm_version, args.lang or None)

    # Save ProGraML graph
    pg.save_graphs(args.out, [g])

    # Save a JSON view for quick inspection
    nx_g = pg.to_networkx(g)
    data = json_graph.node_link_data(nx_g)
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(data, f)

    print(f"Wrote: {args.out}")
    print(f"Wrote: {args.json}")


if __name__ == "__main__":
    main()

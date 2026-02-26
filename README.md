# ProGraML Dataset Pipeline (No DGL)

This repo reads the ProGraML *dataset* protobufs directly (no ProGraML/DGL install).
It builds a basic GCN over the reachability labels.

## Install

```bash
uv sync
```

## Generate protobuf bindings

```bash
uv run bootstrap_proto.py
```

## Train a baseline GNN

```bash
uv run gnn_train_programl.py \
  --graphs data/dataflow/graphs \
  --labels data/dataflow/labels/reachability \
  --reverse-edges \
  --max-graphs 200
```

## Run ablations

```bash
uv run gnn_train_programl.py \
  --graphs data/dataflow/graphs \
  --labels data/dataflow/labels/reachability \
  --reverse-edges \
  --max-graphs 200 \
  --epochs 20 \
  --run-ablations \
  --include-random-root-ablation
```

This prints a markdown table with: `IoU`, `F1`, `Prec`, `Rec` (macro-averaged across test graphs), plus a one-paragraph interpretation.

## Notes

- This uses the ProGraML protocol buffer schema from the paper docs.
- Reachability labels are read from `ProgramGraphFeaturesList` files.

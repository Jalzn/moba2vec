# moba2vec

Hierarchical self-supervised spatiotemporal representation learning for professional Dota 2 replays (patches 7.40 and 7.41), targeting tactical play/match retrieval, team style modeling, and universal downstream Sports Analytics tasks.

Start with:
- [AGENTS.md](AGENTS.md) — research and engineering rules.
- [docs/proposal.md](docs/proposal.md) — research proposal, architecture, and staged roadmap (Stages 0–4).
- [docs/decisions.md](docs/decisions.md) — frozen methodological and engineering decision records (`D1..Dn`).
- [paper/outline.md](paper/outline.md) — target paper figures and tables compass.

## Layout

```text
moba2vec/
├── AGENTS.md                  # Research & engineering rules
├── docs/                      # proposal.md, decisions.md, lab-notebook.md
├── paper/                     # outline.md and auto-generated tables/
├── configs/                   # TOML configs for Stage 1+ arms
├── results/                   # Lightweight JSON metrics and manifests only
├── src/moba2vec/              # Flat, modular pure-PyTorch package
├── scripts/                   # prepare_splits, prepare_data, stage0_gate, run_experiment, report, check.sh
└── tests/                     # Fast CPU unit tests
```

All raw `.jsonl.zst` replays, sharded `.npy` memmap tensors, `.safetensors` checkpoints, and embeddings live **outside** this repository in `MOBA2VEC_STORAGE_ROOT` (default: `~/moba2vec-storage`).

## Setup (single Python environment)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Checks (laptop / CPU)

Runs `ruff format --check`, `ruff check`, `mypy`, `basedpyright --warnings` (warnings fail as errors), and CPU unit tests:

```bash
scripts/check.sh
```

## Execution (on `infinity-h100-1`)

```bash
export MOBA2VEC_STORAGE_ROOT=~/moba2vec-storage

# 1. Audit matches.csv and freeze zero-leakage splits (Splits A, B, C)
python scripts/prepare_splits.py --storage-root "$MOBA2VEC_STORAGE_ROOT"

# 2. Convert .jsonl.zst dumps to sharded float16 .npy memmap tensors
python scripts/prepare_data.py --storage-root "$MOBA2VEC_STORAGE_ROOT" --profile pro_v1

# 3. Stage 0 Gate (CPU integrity + GPU I/O & VRAM benchmark)
python scripts/stage0_gate.py --storage-root "$MOBA2VEC_STORAGE_ROOT" --mode cpu
python scripts/stage0_gate.py --storage-root "$MOBA2VEC_STORAGE_ROOT" --mode gpu

# 4. Run an experiment arm and regenerate paper tables
python scripts/run_experiment.py --config configs/stage1a_lgbm_1hz.toml
python scripts/report.py
```

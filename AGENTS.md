# Research & Engineering Rules (`AGENTS.md`)

This file defines how we conduct research and write code in `moba2vec`. Follow these rules in every session to keep the repository small, reproducible, and publication-ready.

## 1. Language
- Communicate with the researcher in **Brazilian Portuguese**.
- Write everything stored in the repository in **English** (code, docstrings, comments, docs, file names, commit messages).

## 2. Repository Structure & Single Source of Truth
- `docs/proposal.md` — research problem, hypotheses, architecture, and staged roadmap (Stages 0, 1A, 1.5, 2, 3, 4).
- `docs/decisions.md` — short numbered methodological/engineering decision records (`D1..Dn`, 4–6 lines each) explaining *why* key choices were made.
- `docs/lab-notebook.md` — chronological research log (append-only, ~10 lines per run: Date/Stage/Commit, Hypothesis written *before* running, Runs/Configs, Qualitative reading, Decision). Never rewrite past entries; append a new entry to record corrections.
- `paper/outline.md` — target paper tables and figures. Acts as a compass: every new experiment must map to a planned table, figure, or stage gate.
- `results/<stage>/<run>/` — lightweight aggregate JSONs only (`summary.json`, `manifest.json`, `history.json`, `config_resolved.toml`). Every reported number must trace back to a file here.
- `paper/tables/` — Markdown and LaTeX tables generated **automatically** by `scripts/report.py` from `results/`. **Never transcribe experiment numbers by hand.**
- `configs/`, `src/moba2vec/`, `scripts/`, `tests/` — TOML experiment configs, pure-PyTorch package (flat modular layout), entry scripts, and CPU unit tests.

## 3. Pace & Collaboration
- Work one small, reviewable step at a time.
- Before writing a new module or script, present a brief plan (what it does and why) and wait for approval.
- Do not commit, push, or launch GPU jobs on `infinity-h100-1` without explicit approval.
- A short approval applies only to the pending question. If a task uncovers an unexpected problem, report it and stop instead of chasing it unprompted.

## 4. Code Quality & Architecture
- Keep the codebase small, modular, and readable: **pure PyTorch in a single Python environment (`>=3.12`)** (avoid heavy/fragile dependencies like `faiss`, `POT`, `gensim`, `zarr`, `h5py`, `flash-attn`, `catboost`, `pandas`, `pyg`).
- Keep feature offsets, $\mathcal{T}_{\text{swap}}$ sign rules, and B1 Event-Tag-Masked indices centralized in `src/moba2vec/schema.py` (single source of truth).
- Every code change must pass `scripts/check.sh` with **0 errors and 0 warnings**:
  `ruff format --check`, `ruff check` (including `ANN`), `mypy`, `basedpyright --warnings`, and CPU `unittest`.
- Never overwrite existing output directories (`mkdir(exist_ok=False)`) or `.safetensors` checkpoints.
- Do not create ad-hoc scratch note files in `docs/`. Keep prose strictly within `proposal.md`, `decisions.md`, `lab-notebook.md`, and `paper/outline.md`.

## 5. Scientific Rigor (Non-Negotiable Domain Rules)
- **Before running an experiment:** record a short 2–3 line hypothesis/expectation in `docs/lab-notebook.md` and name which `paper/outline.md` table, figure, or stage gate it serves.
- **B1 Dual-Mode Anti-Circularity Mandate:** never report Benchmark 1 (*Tactical Moment Retrieval*) in *Full-Stream* mode alone. Every B1 log and generated table must report **(i) Full-Stream** and **(ii) Event-Tag-Masked** (masking `SMOKE_ACTIVATED`, `ROSHAN_KILL`, `AEGIS`, `GLYPH_USED`, and building deaths) side by side.
- **Series-Level Statistical Inference Only:** never compute confidence intervals, standard errors, or p-values at the tick (1 Hz) or segment (30 s) level. All uncertainty must use **Cluster Bootstrap stratified by `series_group_id`** ($B = 2{,}000$, mapping `series_id == 0` to `solo_{match_id}`) and paired permutation tests with **Holm-Bonferroni** correction ($\alpha = 0.05$).
- **Collapse & Confounder Guardrails:** every SSL checkpoint must log **RankMe** and **Alignment & Uniformity** (immediate gate failure if $\text{RankMe} < 0.25 \cdot d_z$). Every B3 (*Match/Team Retrieval*) table must include *Draft-Only*, *Economy-Only*, and *Duration+Score* confounders, paired **B3b** ($\text{Jaccard}_{\text{hero}} \le 0.2$, $|\Delta T| \le 300\text{ s}$, same outcome), and **Linear CKA** against confounders.
- **Strict Online Causality & Pause Hygiene (B4):** in all B4 tasks (*Win Probability*, *Short-Horizon VAEP*, *Teamfights*), never use bidirectional attention over $t' > t_{\text{query}}$, never include features depending on total match duration $T$ (e.g., relative progress $t_k / T$), and exclude paused matches whose residual PAVA alignment error exceeds $|\Delta t_{\text{death}}| > 1\text{ s}$.
- **Tier Purity & League Stratification:** primary evaluation is strictly `tier=professional`, stratified by audited `leagueid` taxonomy (`tier1_lan`, `tier2_pro`, `open_national_qualifier`, `excluded`). Any use of `tier=excluded` in SSL pretraining must obey the split timestamp cutoff and be explicitly ablated against `professional`-only pretraining.
- **7.40-Only Development vs. Locked Confirmation (`allow_test=True`):** all development, tuning, and ablations (Stages 1A–3) run exclusively on Patch `7.40` (`B_train` / `B_val`). Patch `7.41` (`B_test`) and `A_test` stay locked behind `allow_test=True` + `--confirm-frozen-eval` (logged to `results/test_access_audit.log`) until `v1.0-freeze` in Stage 4.
- **Tuning Parity & Exact Invariance CI:** tabular (LightGBM 1 Hz & 1/60 Hz) and neural baselines must receive documented validation tuning budgets on `B_val`. Level 0 changes must pass exact $S_5 \times S_5$ permutation invariance ($< 10^{-5}$ in `fp32`) and exact $\pm$ equivariance under $\mathcal{T}_{180}$ in CI.

## 6. Execution & Storage (`infinity-h100-1`)
- Training, large-scale ETL, and full evaluation run on `infinity-h100-1` (1x NVIDIA H100 80 GB). Check GPU utilization (`nvidia-smi`) and disk space before launching jobs.
- Raw `.jsonl.zst` dumps, sharded `.npy` memmap tensors (`dev_v1`, `pro_v1`, `full_v1`), `.safetensors` checkpoints, and pre-extracted embeddings stay **outside Git** in `MOBA2VEC_STORAGE_ROOT` (default: `~/moba2vec-storage`) and are never committed.
- Synchronize code to `infinity-h100-1` cleanly via Git — never leave unversioned hotfixes on the GPU host.

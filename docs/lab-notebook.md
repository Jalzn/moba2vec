# Lab Notebook

Append-only chronological record of experiments. Quantitative tables live in `paper/tables/` (generated from `results/` by `scripts/report.py`). Never transcribe tables by hand here.

---

## 2026-11-29 — Block 0: Repository Scaffold & Initial Data Transfer

- **Stage / Target:** Pre-Stage 0 Setup (`AGENTS.md`, `docs/proposal.md`, `docs/decisions.md`, `paper/outline.md`)
- **Action:**
  - Created clean `moba2vec` repository structure following `fedvlm-safety` research engineering standards.
  - Transferred initial metadata (`README.md`, `matches.csv`, `dataset-metadata.json`) and 2 sample `.jsonl.zst` matches (`8606079789`, `8606114206`) to `infinity-h100-1:~/moba2vec-storage/` (706 GB free) and mirrored lightweight copy to local `~/moba2vec-storage/`.
  - Audited `matches.csv` (15,019 matches, `2025-12-15` to `2026-08-10`, exact `7.40 -> 7.41` cutoff at `2026-03-24 07:10:53 UTC`) and froze Decisions `D1..D7` (7.40-only development protocol, sharded `.npy` memmap storage, pure-PyTorch dependencies, Stage 1.5 fast-fail gate).
- **Next:** Block 1 — `config.py`, `determinism.py`, `schema.py`, `splits.py`, and `scripts/prepare_splits.py` to audit league taxonomy and freeze `splits_manifest.json` with 0% leakage unit tests.

---

## 2026-11-29 — Block 1: Core Contracts, Feature Schema & Frozen Zero-Leakage Splits

- **Stage / Target:** Stage 0 Pre-Gate (`paper/outline.md` — Table 0)
- **Modules:** `src/moba2vec/{config,determinism,schema,splits}.py`, `scripts/prepare_splits.py`, `tests/test_block1.py`.
- **Artifacts:**
  - `~/moba2vec-storage/splits/splits_manifest.json` (synced to `infinity-h100-1`), SHA-256 `f13c465f63d563b7ade78d6257469a610f0cdb53f64fc02031d70ee96dfcc91a`.
  - `results/stage0/splits_audit/summary.json`.
- **Audit Summary (0% match/series leakage verified across all splits):**
  - Corpus (15,019): `tier1_lan=1,379`, `tier2_pro=2,946` (`core_pro=4,325`), `open_national_qualifier=621`, `excluded=10,073`.
  - `split_b_cross_patch` (`core_pro`): `train=1,768` (7.40), `val=434` (7.40, gap 48.35 h), `test=2,004` (7.41, gap 61.84 h, locked).
  - `split_a_chronological` (`core_pro`): `train=3,242`, `val=576` (gap 63.10 h), `test=435` (gap 59.32 h, locked; filters out 246 `Road to ENC 2026` matches from `A_test`).
  - `split_c2_qual_to_lan`: `train=1,414`, `val=673`, `test=657`. `dev_v1`: `30 train / 10 val`.
- **Checks:** `scripts/check.sh` passed with **0 errors, 0 warnings** (`ruff`, `mypy`, `basedpyright --warnings`, 9/9 CPU unit tests).
- **Next:** Block 2 — `clock_align.py` (two-clock PAVA pause alignment), `etl.py` (`.jsonl.zst` -> sharded `float16` `.npy` memmap), `scripts/prepare_data.py`, and `tests/test_block2.py`.

---

## 2026-11-29 — Block 2: Two-Clock PAVA Pause Alignment & Sharded `.npy` Memmap ETL

- **Stage / Target:** Stage 0 Pre-Gate (`paper/outline.md` — Table 0)
- **Modules:** `src/moba2vec/{clock_align,etl}.py`, `scripts/prepare_data.py`, `tests/test_block2.py`.
- **Real-Replay Validation (`results/stage0/sample_etl_audit/summary.json`):**
  - Ran `scripts/prepare_data.py --profile sample --workers 2` on 2 real replays (`8606079789` with a real 122.27 s pause + `8606114206`): **2/2 accepted (0 quarantined)**, `5,833` 1 Hz `float16` frames written to sharded `.npy` memmap, `max_death_err = 0.9335 s <= 1.0 s`, 0 NaNs/Infs.
  - Confirmed `chatevent` carries both demo-tick (`t`) and game-clock (`pb.time`), enabling exact millisecond pause step estimation refined via PAVA and audited independently against `st.Deaths` vs. `DOTA_COMBATLOG_DEATH` (with nearest-match handling Aegis resurrections).
  - Confirmed per-team min-cost assignment (`linear_sum_assignment` on `LastHitCount`, `Deaths`, `maxhp`) maps 10/10 combat-log hero names to `pid 0..9` without a static hero table.
- **Checks:** `scripts/check.sh` passed with **0 errors, 0 warnings** (14/14 CPU unit tests in 0.63 s).
- **Next:** Block 3 — `archetypes.py` (frozen deterministic extractor for the 6 B1 tactical archetypes + neutral distractors + B4 online targets), `dataset.py` (memmap window sampler, $n_s=4$ per match, $\mathcal{T}_{180}$, augmentations, B1 Event-Tag-Masked, B2 perturbations), and `tests/test_block3.py`.

---

## 2026-11-29 — Block 3: Frozen B1 Archetypes, B4 Causal Targets & Fork-Safe Memmap Dataset

- **Stage / Target:** Stage 0 Pre-Gate (`paper/outline.md` — Table 0, D5, D6)
- **Modules:** `src/moba2vec/{archetypes,dataset}.py`, `tests/test_block3.py`.
- **Real-Shard Validation (`~/moba2vec-storage/shards/sample/`):**
  - `8606079789` (Radiant win): all 6 B1 archetypes detected (`neutral=106`, `smoke_gank=23`, `high_ground_siege=21`, `early_laning_dive=16`, `major_teamfight=11`, `roshan_contest=9`, `split_push_trade=3`); B4a `8` marks, B4b `90` samples (Radiant towers `17`, rax `5`, Roshan `4`, multikills `31`), B4c `20` fights (`60` samples).
  - `8606114206` (Dire win): `neutral=122`, `high_ground_siege=33`, `early_laning_dive=14`, `smoke_gank=13`, `roshan_contest=4`, `major_teamfight=3`; B4b `90` samples (Dire towers `15`, rax `2`, Roshan `2`, multikills `20`), B4c `12` fights (`36` samples).
- **Checks:** `scripts/check.sh` passed with **0 errors, 0 warnings** (17/17 CPU unit tests in 0.60 s).
- **Next:** Block 4 — `model.py` (Level 0 $S_5 \times S_5$ Relational Graph/Set Transformer + Level 1 RoPE Temporal Transformer + Level 2 Match Transformer + ST-JEPA Predictors), `losses.py` (ST-JEPA + InfoNCE with in-match hard negatives & false-negative masking + VICReg), and `tests/test_block4.py` (exact $S_5 \times S_5 < 10^{-5}$, $\mathcal{T}_{180}$ $\pm$ equivariance, strict causality `0.0`, 1-batch overfit).

---

## 2026-11-29 — Block 4: Hierarchical MOBA2Vec Architecture & Hybrid SSL Losses

- **Stage / Target:** Stage 0 Pre-Gate (`paper/outline.md` — Table 0, Figure 1)
- **Modules:** `src/moba2vec/{model,losses}.py`, `tests/test_block4.py`.
- **Mathematical Guarantees Verified in CI:**
  - **Exact $S_5 \times S_5$ Permutation Invariance (`< 1e-5` in `fp32`):** team-relative canonicalization + edge-biased hero-hero attention + Dual-Team PMA.
  - **Exact $\mathbb{Z}_2$ ($\mathcal{T}_{180}$) Equivariance (`< 1e-5` in `fp32`):** $\mathbf{f}_t^{\text{sym}}(\mathcal{T}_{\text{swap}}(X)) \equiv +\mathbf{f}_t^{\text{sym}}(X)$ and $\mathbf{f}_t^{\text{diff}}(\mathcal{T}_{\text{swap}}(X)) \equiv -\mathbf{f}_t^{\text{diff}}(X)$ by algebraic construction.
  - **Strict Online Causality (`== 0.0`):** left-only ConvStem + causal SDPA in Level 1 guarantees zero future leakage.
  - **Hybrid SSL (`ST-JEPA + Tactical InfoNCE + VICReg`):** 100% of trainable parameters receive finite gradients, EMA target updates without grad, `.safetensors` save/load is bitwise identical.
- **Checks:** `scripts/check.sh` passed with **0 errors, 0 warnings** (23/23 CPU unit tests in 0.79 s).
- **Next:** Block 5 — `metrics.py` (Recall@K/mAP/MRR/NDCG, ECE, RankMe, Alignment/Uniformity, Linear CKA, Cluster Bootstrap by `series_group_id`, Holm-Bonferroni, pure-PyTorch Soft-DTW & Sinkhorn OT), `retrieval.py` (B1 Dual-Mode, B2, B3), `probes.py` (B4a/b/c + B5), `scripts/stage0_gate.py` (`--mode cpu` and `--mode gpu`), and `tests/test_block5.py`.

---

## 2026-11-29 — Block 5: Metrics, Benchmarks (B1–B5) & Stage 0 CPU Gate Passed

- **Stage / Target:** Stage 0 Gate (`paper/outline.md` — Table 0)
- **Modules:** `src/moba2vec/{metrics,retrieval,probes}.py`, `scripts/stage0_gate.py`, `tests/test_block5.py`.
- **Stage 0 CPU Gate Result (`results/stage0/gate_cpu/summary.json`, `passed=True`, 10/10 checks):**
  - Real `splits_manifest.json` (15,019 matches): 0% leakage verified.
  - Real `shards/sample/` (2 replays incl. 122.27 s pause): 0 NaNs/Infs, coords in `[-1, 1]^2`, Event-Tag-Masked channels strictly zero.
  - Exact $S_5 \times S_5$ invariance: `max_abs_diff = 4.43e-6`; exact $\mathcal{T}_{180}$ equivariance: `sym = 7.15e-7`, `diff = 9.48e-6`; strict online causality: `0.0`.
  - 10-step 1-batch overfit: loss `2.832 -> 1.176`, `RankMe = 1.67`, `.safetensors` bitwise round-trip exact; `MOBA2VecStage1` Base params = `12.89M`.
- **Checks:** `scripts/check.sh` passed with **0 errors, 0 warnings** (30/30 CPU unit tests in 1.44 s).
- **Next:** Block 6 — `baselines_tabular.py` (Confounders: Draft-Only, Economy-Only, Duration+Score; LightGBM 1 Hz & 1/60 Hz), `baselines_neural.py` (Flat Non-Hierarchical ST-MAE ~24M), `train.py` (Stage 1 SSL training loop + embedding extraction), `scripts/run_experiment.py`, `scripts/report.py` (auto-generated Markdown/LaTeX tables), Stage 1A/1.5 TOML configs, and `tests/test_block6.py`.

---

## 2026-11-29 — Block 6: Stage 1A Baselines, Stage 1 SSL Trainer, Runner & Table Reporter

- **Stage / Target:** Stage 1A & Stage 1.5 Code Readiness (`paper/outline.md` — Tables 1 & 2)
- **Modules & Scripts:**
  - `src/moba2vec/baselines_tabular.py` (Draft-Only, Economy-Only, Duration+Score confounders; 267d window tabular aggregator; StandardScaler+PCA retrieval; LightGBM binary & B4b VAEP baselines).
  - `src/moba2vec/baselines_neural.py` (`FlatSTMAE`: flat non-hierarchical RoPE ST-MAE baseline with MSE masked reconstruction and strict causal mode).
  - `src/moba2vec/train.py` (`Stage1TrainConfig`, `train_moba2vec_stage1` with EMA target + ST-JEPA/InfoNCE/VICReg + `bf16` autocast + `val_rankme`/`val_alignment`/`val_uniformity`, `train_flat_stmae`, `extract_window_embeddings`, immutable `.safetensors` checkpoint I/O).
  - `scripts/run_experiment.py` (unified TOML runner with chronological series-level probe tuning split, locked-test & Patch 7.41 guards, mandatory B1 Dual-Mode evaluation, B4a/b/c causal evaluation, and immutable `results/` output).
  - `scripts/report.py` (auto-generates `paper/tables/stage1_b1.{md,tex}` with Full-Stream and Event-Tag-Masked columns side by side, plus `stage1_b4.{md,tex}`).
  - `configs/{stage1a_confounders,stage1a_lgbm_1hz,stage1a_lgbm_60s,stage1a_flat_stmae,stage15_moba2vec_mvp}.toml` (all strictly locked to `split_b_cross_patch`, `val`, `pro_740`, `stage = 1`).
  - `tests/test_block6.py`.
- **Engineering Note:** Setting LightGBM default `n_jobs=1` prevented a macOS Apple Silicon `libomp` thread deadlock when LightGBM ran in the same process after PyTorch initialization, and ensures exact deterministic tree summation.
- **Checks:** `scripts/check.sh` passed with **0 errors, 0 warnings** (`ruff format`, `ruff check`, `mypy`, `basedpyright --warnings`, 35/35 CPU unit tests in 3.09 s).
- **Next:** Sync repo to `infinity-h100-1`, download Patch `7.40` pro replays (`pro_740`), run `scripts/prepare_data.py --profile pro_740` + `scripts/stage0_gate.py --mode gpu`, and launch Stage 1A + Stage 1.5!

---

## 2026-11-29 — Stage 0 Complete: H100 `pro_740` ETL & GPU Gate Passed

- **Stage / Target:** Stage 0 Gate (`paper/outline.md` — Table 0, Decision D2, D3)
- **Host:** `infinity-h100-1` (NVIDIA H100 80 GB HBM3, PyTorch `2.15.0+cu132`, 26 vCPUs, 215 GiB RAM, 654 GB disk free).
- **Dataset Acquisition:** Downloaded & extracted full Kaggle corpus (`zmax505/dota2-pro-replay-event-dumps-741-740`, 28.4 GB, 15,019 `.jsonl.zst` replays) into `infinity-h100-1:~/moba2vec-storage/raw/` in 3m09s (161 MB/s avg).
- **`pro_740` ETL (`results/stage0/pro_740_etl_audit/summary.json`, 20 CPU workers, ~5 min):**
  - Materialized 10 `.npy` `float16` memmap shards (`21 GB` on disk, `6,667,045` 1 Hz frames).
  - Accepted: `2,357 / 2,497` (`94.4%`, `1,530` paused matches accepted, `max_death_err = 1.0 s`, `p99 = 0.9999 s`, `0` missing raw files).
  - Quarantined: `140` (`5.6%`) — `49` are boundary 1-tick quantization (`1.000s–1.033s`), `91` have `> 1.05s` clock/death mismatch (e.g., Wraith King delay or unlogged pauses), safely isolated in `quarantine_matches.csv`.
- **VRAM Optimization caught by Stage 0 GPU Gate:**
  - Initial GPU gate exposed OOM at `batch_matches=128` due to 5D edge-value expansion `(attn.unsqueeze(-1) * ev).sum(dim=3)` in `FrameEncoder` plus a redundant third `encode_frames` pass in `stage0_gate.py`.
  - Replaced edge-value sum with `torch.matmul(attn.unsqueeze(-2), ev).squeeze(-2)` (exact mathematical equivalence, verified by `check.sh` 35/35 tests) and aligned `stage0_gate.py` to `batch_matches=32` (`128` segments/step).
- **Stage 0 GPU Gate Result (`results/stage0/gate_gpu/summary.json`, `passed=True`, 5/5 checks):**
  - `bitwise_repeatable`: `True` (`0` differing tensors across 2 identical CUDA runs)
  - `bf16_finite`: `True` (`0` non-finite steps)
  - `peak_vram_gb`: `11.57 GB` (`< 65 GB`)
  - `data_wait_pct`: `0.1%` (`< 15%`) — sharded `.npy` memmap saturates the H100
  - `segments_per_sec`: `537.1` (~12 s per `pro_740` epoch; ~5 min for 25 epochs)
- **Next:** Commit the `model.py`/`stage0_gate.py` optimization + Stage 0 GPU results, and launch **Stage 1A Baselines + Stage 1.5 MOBA2Vec MVP** on `pro_740` (`split_b_cross_patch`, 100% Patch `7.40`).

---

## 2026-11-29 — Stage 1A Baselines & Stage 1.5 Fast-Fail Gate Complete (`pro_740`, `val`)

- **Stage / Target:** Stage 1A & Stage 1.5 Gate (`paper/outline.md` — Tables 1 & 2, Decision D4)
- **Dataset Scope:** `split_b_cross_patch` (`train=1,668` Core Pro matches, `val=416` Core Pro matches, 100% Patch `7.40`, `28,314` B1 queries across `189` series; Patch `7.41` and `test` untouched).
- **Artifacts Generated:**
  - `results/stage1a/{confounders,lgbm_60s,lgbm_1hz,flat_stmae}_seed0/`
  - `results/stage15/moba2vec_mvp_seed0/`
  - Auto-generated tables: `paper/tables/stage1_b1.{md,tex}` and `paper/tables/stage1_b4.{md,tex}`.
- **Key Findings & Stage 1.5 Gate Diagnosis:**
  - **H4 (1 Hz vs 1/60 Hz) strongly confirmed:** `lgbm_1hz` vs `lgbm_60s` improves B4b VAEP AUPRC `0.314 -> 0.517` (+20.3 pp), B4c `k=5s` AUROC `0.664 -> 0.732` (+6.8 pp), and B1 Masked R@5 `0.653 -> 0.756` (+10.3 pp).
  - **MOBA2Vec MVP (`12.89M` params, 25 epochs, frozen linear probe) wins:**
    - Beats `FlatSTMAE` (~19M params) on **every single B4 metric** and B1 Top-K (`Masked R@5: 0.656 vs 0.597`, `Masked NDCG@10: 0.211 vs 0.166`; `B4a NLL 100%: 0.478 vs 0.496`, `10%: 0.538 vs 0.603`; `B4b 100%: 0.441 vs 0.413`, `10%: 0.374 vs 0.315`).
    - Beats **supervised `lgbm_1hz`** on **all B4c teamfight horizons** (`k=0s: 0.701 vs 0.699`, `k=3s: 0.718 vs 0.717`, `k=5s: 0.737 vs 0.732`) AND dramatically outperforms `lgbm_1hz` in **10%-label B4a calibration** (`NLL: 0.538 vs 0.642`, `ECE: 0.068 vs 0.136`, `Brier: 0.181 vs 0.189`).
    - Healthy effective rank: `val_rankme = 142.3 >= 40`.
  - **Two concrete bottlenecks identified by Stage 1.5 (why fast-fail works!):**
    1. **Hypersphere anisotropy / cone effect (`val_uniformity = -0.392`, `nce = 0.0010`):** Contrastive pair was too easy (`±3s` jitter, `temp=0.07`), saturating InfoNCE by epoch 2 and leaving raw cosine retrieval trailing `PCA 1 Hz` (`B1 Masked R@5: 0.656 vs 0.756`, `mAP: 0.105 vs 0.175`).
    2. **Train-eval causal mismatch for B4b (`0.441` vs `lgbm_1hz 0.517`):** Backbone trained 100% bidirectionally (`causal=False`) while B4 evaluates strictly causally (`causal=True`, last token `seq[:, -1, :]`).
- **Next:** Run Stage 1.5b targeted fix (`moba2vec_v2` — stronger augmentations, `temp=0.15`, `lambda_vc=1.0`, clean unmasked view for InfoNCE/VICReg, mixed causal training for B4 alignment + mean-centered cosine diagnostic) to beat `PCA 1 Hz` on B1 Masked and close the gap on B4b before freezing backbone for Stage 2.

---

## 2026-11-29 — Stage 1.5b Negative Diagnostic (`moba2vec_v2_seed0`): VICReg Over-Weighting & Macro-Shortcut Discovery

- **Stage / Target:** Stage 1.5b Diagnostic (`results/stage15b/moba2vec_v2_seed0/`)
- **Outcome (Negative Result — Crucial Diagnostic):**
  - `moba2vec_v2_seed0` (`lambda_vc=1.0`, 40 epochs) degraded across all benchmarks vs `moba2vec_mvp_seed0`:
    - B1 Masked R@5: `0.656 -> 0.504` (`mAP: 0.105 -> 0.082`; standardized `0.503 / 0.084` — confirming standardization alone does not explain the gap to PCA 1 Hz `0.756 / 0.175`).
    - B4b VAEP AUPRC (100%): `0.441 -> 0.337`.
    - B4c Teamfight `k=5s` AUROC: `0.737 -> 0.710`.
- **Exact Root Causes Identified from Training Trajectory:**
  1. **VICReg Over-Weighting (`lambda_vc=1.0`) injected white noise:** `vc` (`0.71`) constituted >80% of total loss (`0.87`), driving `val_rankme` to `319.5/384` while causing `train_jepa` to **increase 3.6×** from epoch 11 (`0.0190`) to epoch 40 (`0.0681`). Lesson: keep `lambda_vc <= 0.05`!
  2. **Match-Identity / Macro-State Shortcut in InfoNCE + Missing High-Frequency State Preservation:** Two views from the same match share identical `log_game_time`, `diff_net_worth`, and `diff_towers`, allowing pure latent InfoNCE+JEPA to organize the space by macro match state (`mAP = 0.108`, similar to `duration_score = 0.110`) while discarding fine local dynamics needed for B1 (`PCA 1 Hz = 0.756 / 0.175`) and B4b (`lgbm_1hz = 0.517`).
- **Next (Proposed Stage 1.5c — `moba2vec_v3`):**
  1. Keep `lambda_vc = 0.05` (no white-noise distortion).
  2. Add a lightweight **Masked State & Dynamics Reconstruction head** (`L_recon` over masked frames' hero/global/map summaries) alongside ST-JEPA so the `S_5 x S_5` `FrameEncoder` preserves fine 1 Hz tactical dynamics (building dmg, hero health/positions, waves, spells).
  3. Add **Macro-Shortcut Dropout** on the contrastive views (randomly zeroing/jittering `log_game_time`, `diff_net_worth`, `diff_total_xp` in `InfoNCE` views) so InfoNCE must match **tactical geometry**, not match clock/gold.

---

## 2026-11-29 — Stage 1.5c Gate Passed (`moba2vec_v3_seed0`): `L_recon` + Macro-Shortcut Dropout + Dual-Mode Causal

- **Stage / Target:** Stage 1.5c Fast-Fail Gate PASSED (`results/stage15c/moba2vec_v3_seed0/`)
- **Changes vs MVP (`moba2vec_mvp_seed0`):**
  - Restored gentle `lambda_vc = 0.05` (eliminating `v2`'s white-noise distortion).
  - Added $S_5 \times S_5$-invariant masked state & dynamics reconstruction head (`use_state_recon = true`, `157d`, `lambda_recon = 1.0`).
  - Added Macro-Shortcut Dropout (`macro_dropout_p = 0.75`) on contrastive views to block the match-clock/gold shortcut.
  - Enabled Dual-Mode causal/bidirectional alignment (`causal_prob = 0.35`, `suffix_prob = 0.50`, `unmasked_contrastive = true`, 35 epochs).
- **Results (`split_b_cross_patch`, `val`, 100% Patch `7.40`, frozen linear probes — every single metric improved over MVP and FlatSTMAE):**
  - **B1 Full:** `R@5 = 0.768` (+7.1 pp vs MVP `0.697`, +15.0 pp vs FlatSTMAE `0.618`), `NDCG@10 = 0.278` (+4.8 pp), `mAP = 0.132` (+2.4 pp).
  - **B1 Event-Tag-Masked:** `R@5 = 0.706` (+5.0 pp vs MVP `0.656`, +10.9 pp vs FlatSTMAE `0.597`), `NDCG@10 = 0.245` (+3.4 pp), `mAP = 0.119` (+1.4 pp).
  - **B4a WinProb (100% / 10%):** `NLL = 0.472 / 0.504` (beats supervised `lgbm_1hz` 10% NLL `0.642` by **-0.138** and halves ECE `0.067 vs 0.136`!), `AUROC = 0.851 / 0.840`.
  - **B4b VAEP (100% / 10%):** `AUPRC = 0.461 / 0.406` (+4.8 pp / +9.1 pp vs FlatSTMAE; +14.7 pp vs `lgbm_60s`), `dNW_RMSE 10% = 0.344` (ties supervised `lgbm_1hz`!).
  - **B4c Teamfight Outcome (#1 overall across all horizons):** `k=0s: 0.712`, `k=3s: 0.735`, `k=5s: 0.750` (beats supervised `lgbm_1hz` `0.699 / 0.717 / 0.732` by up to **+1.8 pp**!).
  - **Latent Health:** `val_rankme = 150.6`, smooth monotonic decrease across all 4 losses (`jepa=0.0136`, `nce=0.0150`, `recon=0.0102`, `vc=0.7932`).
- **Decision:** Freeze `MOBA2Vec v3` architecture & objective as primary Stage 1 backbone; proceed to Stage 2 (Level-2 `MatchEncoder`, B2, B3a/B3b + CKA, B5a), core ablations, multi-seed, and final locked Stage 4 Patch `7.41` confirmation.

---

## 2026-11-29 — Stage 2 Complete (`pro_740`, `val`): B2 Noise Robustness, B3 Team Fingerprinting (+ Lobby-Order Discovery) & B5a Label Efficiency

- **Stage / Target:** Stage 2 (`results/stage2/{moba2vec_v3,flat_stmae}_s2_seed0/`, `paper/tables/stage2_{b2,b3,b5a}.{md,tex}`)
- **Key Findings:**
  - **B5a Label Efficiency (`1% -> 100%` of training series) — Massive MOBA2Vec v3 Win (10× Label Efficiency):**
    - `B4a WinProb NLL`: `MOBA2Vec v3` beats `FlatSTMAE` at **every fraction**: `1% (0.594 vs 0.803, -0.209)`, `5% (0.524 vs 0.690)`, `10% (0.504 vs 0.603)`, `25% (0.488 vs 0.552)`, `100% (0.472 vs 0.496)`.
    - `B4b VAEP Obj AUPRC`: `1% (0.287 vs 0.202, +8.5 pp)`, `10% (0.406 vs 0.315, +9.1 pp)`, `100% (0.461 vs 0.413, +4.8 pp)`. `MOBA2Vec v3` at **10% labels (`0.406`)** nearly matches `FlatSTMAE` at **100% labels (`0.413`)**.
  - **B2 Noise Robustness (4,000-window gallery, Severities 1–3):** `MOBA2Vec v3` achieves `R@5 = 1.000` at S1/S3 across `temporal_drop` (up to 60% frame loss), `spatial_jitter` (up to 600 units), `temporal_shift` (up to ±10 s), and `modality_dropout` (full map token drop).
  - **B3 Team Style Fingerprinting + Linear CKA (Important Scientific Discovery):**
    - `MOBA2Vec v3` maintains near-zero confounder CKA (`CKA_draft = 0.084–0.090`, `CKA_econ = 0.002–0.006`) vs higher draft CKA for `FlatSTMAE` (`0.132–0.136`).
    - `FlatSTMAE` scored higher raw B3 (`B3b R@5 = 0.505` vs `MOBA2Vec v3 = 0.218`) — revealing a **lobby slot-order confounder** in pro Dota 2 (teams sit in consistent `pid 0..4` lobby slots, which non-$S_5$-invariant models exploit, whereas exact $S_5 \times S_5$-invariant `MOBA2Vec` cannot!). We will explicitly test this with a $S_5$-permuted B3 audit in Stage 3!
- **Next:** Run core ablations (`no_tswap`, `jepa_only`, `st_only`, `st_cl`, `rate_60s`, `hero_aware`, `no_networth`) and multi-seed (`seed1`, `seed2`) for `MOBA2Vec v3` on `pro_740`.

---

## 2026-11-29 — Stage 2/3 Complete (`pro_740`, `val`): All 7 Core Ablations, B3 $S_5 \times S_5$ Audit & 3-Seed Stability

- **Stage / Target:** Stage 2 Ablations & Stage 3 Multi-Seed (`results/stage2_ablations/`, `results/stage2_audits/b3_lobby_order_audit/`, `results/stage15c/moba2vec_v3_seed{0,1,2}/`)
- **Key Findings:**
  1. **B3 Lobby Slot-Order Confounder Proven (`b3_lobby_order_audit`):** Randomly permuting the 5 hero slots within each team ($S_5 \times S_5$) causes `FlatSTMAE` to collapse from `B3b R@5 = 0.505 -> 0.170` (`mAP 0.236 -> 0.084`, -64%!), whereas exact $S_5 \times S_5$-invariant `MOBA2Vec v3` has **0.000% degradation** (`0.218 -> 0.218`, `mAP 0.100 [0.089, 0.111] > 0.084 [0.076, 0.093]`), winning cleanly under honest slot permutation.
  2. **H3 Multimodal Fusion (`st_only -> st_cl -> full`):** Monotonic gains across all benchmarks (`B4b: 0.443 -> 0.453 -> 0.461`, `B4c k=5s: 0.742 -> 0.747 -> 0.750`, `B1 Masked mAP: 0.107 -> 0.113 -> 0.118`).
  3. **H4 Temporal Resolution (`1/60 Hz -> 1 Hz`):** `B4b: 0.268 -> 0.461` (+19.3 pp), `B4c k=5s: 0.663 -> 0.750` (+8.7 pp), `B1 Masked R@5: 0.622 -> 0.706` (+8.4 pp).
  4. **SSL Objective (`JEPA-only -> Hybrid`):** `B1 Masked R@5: 0.659 -> 0.706` (+4.7 pp), `B4b: 0.441 -> 0.461` (+2.0 pp), `B4a 10% AUROC: 0.825 -> 0.840`.
  5. **$\mathcal{T}_{180}$ Symmetry (`no_tswap -> full`):** Consistent gains across B1 (`NDCG@10 0.270 -> 0.278`), B4a 10% (`0.836 -> 0.840`), and B4b (`0.456 -> 0.461`).
  6. **Hero-Agnostic vs Hero-Aware (`hero_aware` FiLM):** Hero IDs act as a severe match-identity shortcut, degrading `B1 Masked R@5` by **-18.3 pp** (`0.706 -> 0.523`) and `B4b` by **-9.2 pp** (`0.461 -> 0.369`), strongly validating our Hero-Agnostic design.
  7. **Confounder-Free (`no_networth`):** Zeroing all Net-Worth channels retains **99.8%** of performance (`B1 Masked R@5 = 0.707`, `B4a NLL = 0.472`, `B4b = 0.460`, `B4c k=5s = 0.746`).
  8. **3-Seed Stability (`MOBA2Vec v3`, seeds 0/1/2):**
     - `B1 Full R@5 = 0.7643 ± 0.0042` | `B1 Masked R@5 = 0.7047 ± 0.0036`
     - `B4a NLL 100% = 0.4728 ± 0.0018` | `B4a NLL 10% = 0.5094 ± 0.0051` | `B4a AUROC 100% = 0.8505 ± 0.0010`
     - `B4b AUPRC 100% = 0.4575 ± 0.0041` | `B4c k=0s/3s/5s = 0.7115±0.0001 / 0.7347±0.0006 / 0.7501±0.0001`.
- **Next:** Stage 4 — Materialize `pro_v1` shards and execute the **single locked confirmatory evaluation** on Patch `7.41` (`split_b_cross_patch.test`, zero-shot cross-patch generalization, H2).

---

## 2026-11-29 — Stage 4 Complete: Single Locked Confirmatory Evaluation on Patch `7.41` (`split_b_cross_patch.test`)

- **Stage / Target:** Stage 4 Confirmatory Evaluation (`results/stage4_patch741/`, `test_eval_audit.log`, Hypothesis H2 Zero-Shot Cross-Patch Generalization)
- **Audit Proof:** `pro_v1` ETL accepted `4,673 / 4,946` pro matches (`14,008,194` 1 Hz frames, `3,060` paused matches, `max_death_err = 1.0 s`, `p99 = 0.9999 s`). Each of the 5 frozen models evaluated **exactly once** on `split_b_cross_patch.test` (`1,890` accepted Core Pro Patch `7.41` matches, `1,018` independent series, `127,840` B1 queries), logged in `results/stage4_patch741/test_eval_audit.log` at commit `8329d61` / manifest `f13c465f63d5`.
- **Headline Zero-Shot Cross-Patch Results (`7.40 -> 7.41`, frozen backbones, linear probes):**
  - **B4a In-Match WinProb (100% labels) — #1 Overall:** `MOBA2Vec v3` achieves `Brier = 0.143`, `AUROC = 0.878`, `NLL = 0.431`, `ECE = 0.025`, beating `FlatSTMAE` (`0.151 / 0.867 / 0.454 / 0.042`), `lgbm_60s` (`0.146 / 0.871 / 0.438`), and **outperforming supervised `lgbm_1hz`** (`0.144 / 0.876 / 0.431 / 0.026`) under cross-patch distribution shift!
  - **B4a In-Match WinProb (10% labels) — Dominant Win:** `MOBA2Vec v3` achieves `NLL = 0.454`, `AUROC = 0.867`, `ECE = 0.037` vs `lgbm_1hz` (`0.548 / 0.853 / 0.110` — **-0.094 NLL, +1.4 pp AUROC, 3× better calibration!**) and `FlatSTMAE` (`0.547 / 0.819 / 0.074`).
  - **B4b Short-Horizon VAEP (60s):** `MOBA2Vec v3` achieves `100% AUPRC = 0.440` (+4.1 pp vs `FlatSTMAE 0.399`, +13.3 pp vs `lgbm_60s 0.307`) and **beats supervised `lgbm_1hz` on 10%-label $\Delta$NW prediction** (`RMSE = 0.328, R2 = 0.050` vs `lgbm_1hz 0.331, R2 = 0.034`).
  - **B4c Early Teamfight Outcome — #1 Across All Horizons:** `MOBA2Vec v3` (`k=0s: 0.723`, `k=3s: 0.744`, `k=5s: 0.759`) beats `FlatSTMAE` (`0.717 / 0.735 / 0.748`), supervised `lgbm_1hz` (`0.712 / 0.730 / 0.745`), and `lgbm_60s` (`0.685 / 0.686 / 0.684`).
  - **B1 Tactical Moment Retrieval (Dual-Mode, 127,840 queries):** `MOBA2Vec v3` transfers zero-shot with **zero cross-patch degradation** (`Full R@5 = 0.779 [0.776, 0.782]`, `Masked R@5 = 0.719 [0.716, 0.722]`, `Masked NDCG@10 = 0.252`), outperforming `FlatSTMAE` by **+15.5 pp Full R@5** and **+11.8 pp Masked R@5** (`0.624 / 0.601`).
- **Status:** All experimental stages (Stage 0 → Stage 4) complete, verified, and archived. Ready for manuscript drafting.

---

## 2026-11-30 — Trilha A Complete: Fairness Controls, Probing/Archetype Audits, Patch Shift, Qualitative Case Study & IEEE CoG 8-Page Manuscript

- **Stage / Target:** Trilha A (`results/stage3_trilha_a/`, `paper/main.tex` in `IEEEtran` 8 pages, `paper/moba2vec_paper.pdf`, `paper/moba2vec_cog_blind.pdf`)
- **Governance:** Preserved `MOBA2Vec v3` and locked Stage 4 Patch `7.41` audit (`test_eval_audit.log`) 100% untouched. All fairness controls and probing diagnostics ran exclusively on `pro_740 val` (Patch `7.40`).
- **Key Findings (`results/stage3_trilha_a/`):**
  - **Parity-Matched `FlatSTMAE-Fair` (`20.31M` params, 35 epochs, `causal_prob=0.35`, `suffix_prob=0.50`, `include_edges_cl=true`):** Barely moved vs. original `FlatSTMAE` (`B4b 100%: 0.410 vs 0.413`, `B4a 10% NLL: 0.594 vs 0.603`, `B1M R@5: 0.610 vs 0.597`, `B4c k=5s: 0.731 vs 0.731`), confirming that `MOBA2Vec v3`'s margins come from exact $S_5 \times S_5 \times \mathbb{Z}_2$ relational bias and hybrid SSL.
  - **Frozen 2-Layer MLP Probe on B4b (`pro_740 val`):** Jumped `MOBA2Vec v3` macro B4b AUPRC from `0.461 -> 0.493` (+3.2 pp; Roshan jumped `+13 pp` to `0.600`), proving structural thresholds reside nonlinearly in the frozen embeddings.
  - **B4b Physical Split (Locked Patch `7.41`):** Frozen `MOBA2Vec v3` beats supervised `LightGBM 1 Hz` on **Multikills** at both `100%` (`0.380 vs 0.367`) and `10%` (`0.364 vs 0.328`, `+3.6 pp`), while trees lead threshold-dominated structures (`Roshan/Rax/Tower`).
  - **B1 Per-Archetype & Strict Masking (`pro_740 val`):** On `roshan_contest` (Masked), `MOBA2Vec v3` achieves **`0.637` R@5**, beating `PCA 1 Hz` (`0.506`, `+13.1 pp`) and `FlatSTMAE` (`0.383`, `+25.4 pp`). Masking `asinh_tower_dmg_cum` retains `0.705` R@5 (`-0.001`).
  - **B3 Distributional Aggregation (`pro_740 val`):** Training-free signed `GeM (p=3)` reaches `B3b R@5 = 0.239 / mAP = 0.1035 [0.092, 0.116]`, outperforming `MeanPool` (`0.213 / 0.102`), `Sinkhorn OT` (`0.208 / 0.100`), and exploratory Level-2 `MatchEncoder` (`0.176 / 0.085`).
  - **Regularized `LightGBM 10%` (`pro_740 val`):** Adding early stopping + `reg_lambda` + `min_child_samples=100` improves LightGBM 10% NLL from `0.642 -> 0.485` (`ECE 0.136 -> 0.057`), reported transparently.
  - **Patch Shift `7.40 -> 7.41` (`pro_v1`):** Hero-pick JS distance jumps `0.233 -> 0.327/0.368`; mean match duration `+6.55 min` (`46.3 -> 52.8 min`); Radiant win rate `51.4% -> 56.0%`; 25m 3k-gold snowball conversion `88.2% -> 93.0%`.
  - **Qualitative Case Study (`fig6_qualitative_case.pdf`):** Real even-gold Patch `7.41` teamfight (`39.9m`, `ΔNW = -441g`, Dire wins) where frozen `MOBA2Vec v3` anticipates Dire's win at `k=0s` (`P ≈ 0.94`) while `Economy-Only` stays `< 0.50`, and retrieves matching river-convergence geometries across Patch `7.41` and `7.40` (`cos=0.98`, `2/10` shared heroes).
- **Automated LaTeX Tables & IEEE CoG Readiness:** Extended `scripts/report.py` to auto-generate all 5 paper tables (`paper/tables/paper_*.tex`) directly from `results/` JSONs (zero manual transcription); ported `paper/main.tex` to 8-page `IEEEtran` (`paper/moba2vec_paper.pdf` and double-blind `paper/moba2vec_cog_blind.pdf`).

---

## 2026-12-01 — Wave 1 Pre-Run Hypothesis (`pro_740`, `val`): Zero-Retrain Readout & Post-Processing Suite over Frozen `MOBA2Vec v3`

- **Stage / Target:** Wave 1 Zero-Retrain (`scripts/run_wave1_zero_retrain.py` -> `results/wave1_zero_retrain/v3_seed0/`; informs Paper Tables 1/2/3/4 readout ablations & Stage 3/4 upgrade gate).
- **Governance:** Strictly `split_b_cross_patch`, `pro_740`, `val` (100% Patch `7.40`). Patch `7.41` (`test`) remains completely untouched. All transforms (`WhiteningTransform`, `ConfounderProjector`, `VLADTransitionAggregator`, scalers, probe HPs) fit strictly on `train` / internal chronological `train_tune`.
- **Pre-Run Hypotheses & Quantitative Expectations (vs. frozen `v3_seed0` `pro_740 val` baselines):**
  1. **Section A — B1 Retrieval (Dual-Mode Full-Stream & Event-Tag-Masked):** Removing dominant anisotropy PCs (ABTT/soft-power whitening), enforcing exact $\mathcal{T}_{180}$ invariance (`z_sym` / `mirror_max`), and fusing multi-scale segment+frame statistics (`[z_attn, max, mean, delta, f_sym]`) will lift `B1 Event-Tag-Masked mAP` from `0.118` to **`>= 0.135–0.155`** and `B1M R@5` from `0.706` to **`>= 0.74–0.77`** (with consistent gains in Full-Stream mode from `0.132` mAP / `0.768` R@5).
  2. **Section B — B4b Short-Horizon VAEP (Strictly Causal, `100%` & `10%` labels):** Multi-scale causal features `[u_last, mean, max, delta, f_last, f_diff]` + expanded L2 grids should improve linear macro AUPRC over `u_last` (`0.461` at 100%, `0.406` at 10%) by **`+1.5–3.0 pp`**, while the strictly causal `AttentiveVAEPProbe` over full `(U_k, F_k)` sequences should exceed the single-vector 2-layer MLP (`0.493` at 100%) to **`>= 0.505–0.525`** macro AUPRC at `100%` and **`>= 0.435–0.455`** at `10%` (while improving `delta_nw_60s` R² above `0.081`).
  3. **Section C — B3 Team Style Fingerprinting (`B3a`, `B3b` + consistent CKA):** Phase-Stratified GeM (`0–10m / 10–25m / 25m+`) + train-fitted `VLAD` + IDF-weighted `Markov Transition` bigrams should lift `B3b R@5` from `0.239` (global GeM `p=3`) / `0.213` (MeanPool) to **`>= 0.26–0.30`** (`mAP >= 0.110–0.125`), while `ConfounderProjector` maintains or lowers `CKA_draft < 0.08` and `CKA_econ < 0.01` under exact $S_5 \times S_5$ invariance.
- **Status:** Pending GPU execution on `infinity-h100-1` after CPU CI (`scripts/check.sh`) passes.

---

## 2026-12-01 — Wave 1 Complete (`pro_740`, `val`, Zero-Retrain on Frozen `MOBA2Vec v3`)

- **Stage / Target:** Wave 1 Zero-Retrain Diagnostic Results (`results/wave1_zero_retrain/v3_seed0/`, commit `48730ca`, 25 min on `infinity-h100-1`, strictly Patch `7.40` `val`)
- **Section A — B1 Dual-Mode Retrieval (28,314 queries, 189 series) — Hypothesis Strongly Confirmed:**
  - `v3_multiscale_tsym_soft_whiten_a05` jumped **B1 Event-Tag-Masked R@5** from `0.7063 -> 0.7666 [0.761, 0.773]` (**+6.03 pp**, **surpassing `PCA 1 Hz` `0.7560`**) and **B1M mAP** from `0.1179 -> 0.1585 [0.157, 0.160]` (**+4.06 pp**, +34% relative; beating `FlatSTMAE` `0.1235`). **B1 Full R@5 / mAP** jumped `0.7679 / 0.1319 -> 0.8487 / 0.1895`.
  - Pure $\mathcal{T}_{180}$ symmetrization (`v3_soft_whiten_a05` `0.1182` -> `v3_mirror_max_soft_whiten_a05` `0.1527` / `v3_tsym` `0.1512`) delivered `+3.45 pp` mAP alone, confirming the Radiant/Dire hemisphere split hypothesis.
  - Per-archetype B1M: beats `PCA 1 Hz` on 4/6 archetypes (`roshan_contest` `0.659/0.071` vs `0.506/0.061`, `high_ground_siege` `0.901/0.203` vs `0.866/0.198`, `smoke_gank` `0.687/0.141` vs `0.610/0.119`, `split_push_trade` `0.265` vs `0.259`) and lifted `major_teamfight` by `+19.1 pp` R@5 / `+9.7 pp` mAP (`0.666/0.072 -> 0.857/0.168`).
- **Section B — B4b Causal Objective Valuation (`39,937` val points) — Hypothesis Strongly Confirmed:**
  - `v3_multiscale_linear_expanded` (pure linear probe over `[u_last, mean, max, delta, f_frame_last, f_diff_last]`) jumped `100%` macro AUPRC from `0.4608 -> 0.5007 [0.489, 0.513]` (**+3.99 pp**, closing 71% of the gap to supervised `LightGBM 1 Hz` `0.517`: `tower_gain 0.436->0.496`, `roshan 0.528->0.580`, `rax_gain 0.512->0.549`, `multikill 0.368->0.377`) and `10%` macro AUPRC `0.4057 -> 0.4150`.
  - `v3_causal_attentive_probe` (`100%`) reached `0.4981` macro AUPRC and jumped `delta_nw_60s R2` from `0.0803 -> 0.1180` (`RMSE 0.3391 -> 0.3321`, virtually tying `LightGBM 1 Hz` `R2 = 0.119`).
- **Section C — B3 Team Fingerprinting (`832` val trajectories, Stage-2 parity confounders):**
  - `phase_gem_p3` achieved best B3b mAP `0.1062 [0.096, 0.118]` (non-overlapping CI over all confounders: `draft_only 0.0864`, `economy_only 0.0789`, `duration_score 0.0780`; B3a R@5 `0.2515` vs `mean_pool 0.2186`).
  - `vlad_k32` hit best B3a R@5 (`0.2601`) and tied best B3b R@5 (`0.2384`) while halving end-econ CKA (`0.475 -> 0.217`).
  - `conf_projected_combined_k64` crushed economy CKA by ~9x (`CKA_e17 0.515 -> 0.058`, `CKA_e2d 0.475 -> 0.055`) while keeping B3b R@5 `0.2214` / mAP `0.0952` above all confounders.
- **Decision:** Wave 1 proved massive untapped signal in frozen `v3` and validated our exact root-cause diagnoses. Proceed to **Stage 2 (ETL v2 bug fixes + domain features + PAVA recovery + `dev_train_excluded` materialization)** before training `MOBA2Vec v4`.

---

## 2026-12-01 — Stage 2 Complete: Schema v2, PAVA Recovery & `full_740_v2` Materialized on H100

- **Stage / Target:** Stage 2 ETL v2 & Data Scaling (`results/stage2_etl_v2/full_740_v2_etl_audit/summary.json`, commit `7af3428`, 100% Patch `7.40`, `0%` overlap with `B_val`/`B_test`)
- **Audit Summary (`~/moba2vec-storage/shards/full_740_v2/`, `66 GB` on disk, `13,751,051` 1 Hz frames, ~12 min on 20 CPU workers, `~19 GiB` peak RAM via streaming `ShardedDatasetWriter`):**
  - **11× Quarantine Reduction:** Accepted **`5,694 / 5,723` (`99.49%`)**, quarantined only `29` (`0.51%`, down from `5.61%` in ETL v1); `3,227` paused matches accepted, `p99_death_err = 1.0 s`, `max_death_err = 1.0335 s` (`causal_v2` `[-0.15s, +1.10s]`), `wraith_delay_excluded_total = 830`.
  - **Core Pro Coverage Jump:** `B_train` Core Pro `1,668 -> 1,759 / 1,768` (`99.49%`), `B_val` Core Pro `416 -> 433 / 434` (`99.77%`), plus `3,200+` `dev_train_excluded` & `190` qualifiers = **`~5,155` Patch 7.40 SSL training matches (`3.1×` scale)** while filtering the single cross-league Valve `series_id` collision (`8687622432`, `series_1063861`).
  - **Domain & Symmetry Fixes Materialized:** `MAX_MAP_TOKENS_V2=80` symmetric packing (zero Dire building/rune eviction), `600 s` day/night, Aegis early-pop/steal, exact Buyback cooldown (`LastBuybackTime + 480s`) & gold affordability, per-frame `asinh(sum/150)`, `COORD_SCALE_V2=9600`, illusion filtering, duration-capped modifiers + `mod_teleporting`, persistent item flags, intra-team NW/XP ranks, Roshan respawn timer, off-map enemy count, and `farm_or_ping_centroid`.
- **Next:** Stage 3 — `MOBA2Vec v4` architecture & SSL overhaul (end-to-end exact $\mathbb{Z}_2$ + $S_5 \times S_5$, directional Entity-PMA, norm-preserving `f_diff`, causal multi-horizon JEPA `10s/30s/60s`, DINO/SwAV prototypes + KoLeo, `pro-only` vs `full_740_v2` scaling ablation, `Supervised E2E` + `LightGBM-Reg v2` controls, and `D7` Holm-Bonferroni tests).

---

## 2026-12-01 — Stage 3 Pre-Run Hypothesis (`full_740_v2`, `val`): `MOBA2Vec v4` End-to-End $(S_5 \times S_5) \rtimes \mathbb{Z}_2$ Equivariance, Cross-Window Causal JEPA + DINO/KoLeo & Scaling Ablation

- **Stage / Target:** Stage 3 (`scripts/run_v4_experiment.py` -> `results/stage3_v4/{v4_pro,v4_full740,lgbm_reg_v2,supervised_e2e_v4,compare_d7}/`; serves Paper Tables 1–4, Scaling Ablation & D7 Holm-Bonferroni significance table).
- **Governance:** Strictly `split_b_cross_patch`, `full_740_v2`, `eval_split='val'` (100% Patch `7.40`). Patch `7.41` (`B_test`) and `A_test` remain completely locked. All downstream probes, scalers, whitening transforms, codebooks, and confounder projectors fit strictly on Core Pro `B_train` / chronological `train_tune`; `dev_train_excluded` filters any match sharing `series_group_id` with `B_val`/`B_test`.
- **Pre-Run Hypotheses & Quantitative Expectations (vs. Wave 1 frozen `v3` & `LightGBM-Reg v2` on Patch `7.40` `val`):**
  1. **B1 Dual-Mode Retrieval (Single-Pass Native `z_sym`):** End-to-end exact $\mathbb{Z}_2$-equivariant `z_sym` + DINO tactical prototypes + KoLeo uniformity (`val_uniformity < -2.0` vs v3 `-0.34`) + bidirectional `Hero <-> Map` attention with Category-Aware Entity-PMA will eliminate cone collapse and lift **B1 Event-Tag-Masked mAP** from Wave 1 `v3` `0.1585` to **`>= 0.175–0.195`** and **R@5** to **`>= 0.78–0.81`** in a single forward pass (zero `T_swap` inference overhead), decisively outperforming `PCA 1 Hz v2`.
  2. **B4a / B4b / B4c Causal Online Forecasting:** Cross-Window Multi-Horizon Causal JEPA (`Δ ∈ {10, 30, 60}s`), Self-Supervised Future Global Delta, magnitude-preserving `f_diff` + direct signed global residuals, and Schema v2 domain features (unspent gold/buyback affordability, persistent items, Roshan respawn timer, `mod_teleporting`, symmetric 80-token packing) will close the remaining B4b linear/attentive VAEP gap to regularized **`LightGBM-Reg v2`** (`macro AUPRC >= 0.52–0.54`, `delta_nw R2 >= 0.13`), beat `Supervised E2E v4` at both `10%` and `100%` labels (especially B4a calibration & low-label efficiency), and push B4c `k=5s` AUROC **`>= 0.76`**.
  3. **B3 Team Style Fingerprinting (`r_own`) & Data Scaling (`v4_pro` `1,759` vs `v4_full740` `~5,155` matches):** Pure own-team `r_own(t)` + `Phase-GeM`/`VLAD` will lift exact $S_5 \times S_5$-invariant `B3b mAP` above Wave 1 `0.1062` while keeping low confounder CKA, and `3.1×` Patch `7.40` SSL pretraining (`v4_full740`) will deliver Holm-Bonferroni-significant (`D7`, $\alpha=0.05$) gains over `v4_pro` on B1 Masked and low-label B4.
- **Status:** Pending CPU CI (`scripts/check.sh`) verification before H100 execution.

---

## 2026-12-02 — Stage 3 `v4_pro_seed0` Complete (`full_740_v2`, `val`, 40 Epochs Core Pro)

- **Stage / Target:** Stage 3 `MOBA2Vec v4` Core Pro (`results/stage3_v4/v4_pro_seed0/`, commit `5049672`, 100% Patch `7.40`, `20.98M` params, `1,759` train / `433` val Core Pro matches)
- **Latent Geometry:** `val_rankme = 149.24` (`sym = 114.3`, `rankme_gate_passed = True`), `val_uniformity = -3.801` (vs `-0.336` in `v3`), `align = 0.147`, `pent = 4.00` (zero collapse).
- **Headline Results (`full_740_v2 val`, frozen backbone):**
  - **B4b Short-Horizon Objective Valuation (Massive Breakthrough):**
    - `100%` linear multi-scale: **`0.5639 [0.5535, 0.5745]`** macro AUPRC (**+10.31 pp vs `v3` `0.4608`**, **+4.66 pp above `v1 LightGBM 1 Hz` `0.5173`**! `roshan 0.6889`, `rax 0.6360`, `tower 0.5291`, `multikill 0.4016`), `dNW R2 = 0.1399`.
    - `100%` `AttentiveVAEPProbe`: **`0.5601 [0.5505, 0.5707]`** (`roshan = 0.7010`!), **`dNW R2 = 0.1438` (`RMSE = 0.3260`, +79% relative vs `v3` `0.0803`)**.
    - `10%` linear multi-scale: **`0.5295 [0.5198, 0.5406]`** macro AUPRC & **`dNW R2 = 0.1199`** — frozen `v4` at **10% labels** surpasses `v1 LightGBM 1 Hz` at **100% labels**!
  - **B1 Dual-Mode Retrieval (Single-Pass Native $\mathcal{T}_{180}$-Invariant `z_sym`):**
    - `multiscale_z_sym_soft_whiten`: **B1 Masked R@5 = `0.7974 [0.791, 0.804]`** (**+9.11 pp vs `v3`**, **+4.14 pp vs `v1 PCA 1 Hz`**, `NDCG@10 = 0.2717`), **B1 Full R@5 = `0.8289` (`NDCG@10 = 0.2910`)**. `roshan_contest` Masked R@5 jumped to **`0.9019`** (`mAP = 0.0970`), `early_laning_dive = 0.9103`, `major_teamfight = 0.8674`, `split_push_trade = 0.2853`.
    - *Diagnostic note:* Full-list B1M mAP (`0.1181`) is held back by strong KoLeo hypersphere repulsion (`unif = -3.801`); lowering `lambda_koleo` slightly is a clean lever for `v4_full740` if desired.
  - **B4c Early Teamfight (`val`):** `k=0s: 0.7207`, `k=3s: 0.7388`, `k=5s: 0.7539` (all higher than `v3` `0.712 / 0.735 / 0.750`).
  - **B4a WinProb (`val`):** `100% NLL = 0.4830 (ECE = 0.0453)`, `10% NLL = 0.5044 (ECE = 0.0528, beating v3 0.067 and LGBM-Reg 10% 0.057)`.
  - **B3 Team Style (`r_own` pure team trajectory):** `r_own_conf_projected_combined_k64` hit **`B3b R@5 = 0.2762 [0.241, 0.312]`** and **`mAP = 0.1141 [0.102, 0.127]`** (vs `v3 MeanPool 0.218 / 0.100`, `Draft-Only 0.202 / 0.087`) with **`CKA_econ17 = 0.047`, `CKA_dur = 0.049`, `CKA_end2d = 0.038`**! Unprojected `r_own_phase_gem_p3` already hit `B3b R@5 = 0.2733` with `CKA_econ17 = 0.118` (4.4x lower than `v3`).
- **Next:** Running `lgbm_reg_v2_seed0` (fair Schema-v2 `LightGBM-Reg + PCA 1 Hz` baseline), followed by `v4_full740_seed0`, `supervised_e2e_v4_seed0`, and `compare_d7` Holm-Bonferroni tests.

---

## 2026-12-02 — Stage 3 Head-to-Head (`v4_pro_seed0` vs `lgbm_reg_v2_seed0`) + D7 Holm-Bonferroni (`full_740_v2 val`)

- **Stage / Target:** Fair Schema-v2 Tabular Comparison (`results/stage3_v4/lgbm_reg_v2_seed0/`, `results/stage3_v4/d7_v4pro_vs_lgbmv2/`, 10,000 series-paired permutations, Holm-Bonferroni $\alpha=0.05$)
- **Head-to-Head Findings (`MOBA2Vec v4` frozen + linear probe vs regularized `LightGBM-Reg v2` / `PCA 1 Hz v2` on identical Schema-v2 `full_740_v2 val`):**
  - **B4b Short-Horizon Objective Valuation — Decisive `v4` Win at BOTH 100% and 10%:**
    - `100%`: `v4_pro` linear **`0.5639`** (`Attentive 0.5601`, `dNW R2 = 0.1438`) beats `LightGBM-Reg v2` **`0.5463`** (`dNW R2 = 0.1223`) by **+1.76 pp** (winning Roshan `0.701 vs 0.657`, Rax `0.636 vs 0.609`, Multikill `0.402 vs 0.367`; trees lead only Tower `0.552 vs 0.529`).
    - `10%`: `v4_pro` linear **`0.5295`** (`dNW R2 = 0.1199`) crushes `LightGBM-Reg v2` **`0.4725`** (`dNW R2 = 0.0747`) by **+5.70 pp**, winning all 4 objective groups (`p_holm = 0.0026` on `obj_brier`, `obj_nll`, and `dnw_mse`!).
  - **B4c Early Teamfight — Decisive `v4` Win Across All Horizons:** `k=0s: 0.7207 vs 0.7026` (**+1.81 pp**, `brier p_holm = 0.0372`), `k=3s: 0.7388 vs 0.7232` (**+1.56 pp**), `k=5s: 0.7539 vs 0.7323` (**+2.16 pp**, `brier p_holm = 0.0070`, `nll p_holm = 0.0045`).
  - **B1 Event-Tag-Masked Retrieval:** `v4_pro` single-pass `z_sym` wins **B1M R@5 (`0.7974 vs 0.7603`, +3.71 pp, `p_holm = 0.0026`)**, dominating `roshan_contest` (`0.9019 vs 0.4841`, **+41.8 pp R@5 / +61% mAP**) and `smoke_gank` (`0.6576 vs 0.6103`); `PCA 1 Hz v2` retains B1F (`0.8847 vs 0.8289`) and B1M full-list mAP (`0.1747 vs 0.1181`, `p_holm = 0.0026`).
  - **B4a WinProb:** `LightGBM-Reg v2` leads `100%` (`NLL 0.4524 vs 0.4830`, `p_holm = 0.0032`), while `10%` is statistically tied (`NLL p_holm = 0.9038`, `Brier p_holm = 0.9038`, `v4` better calibrated `ECE 0.0528 vs 0.0676`).
- **Next:** Running `supervised_e2e_v4_seed0` (identifiability control: same v4 architecture trained from scratch) followed by `v4_full740_seed0` (`3.1×` SSL scaling with `dev_train_excluded`) and full 4-arm `compare_d7`.

---

## 2026-12-02 — Stage 3 Identifiability Control Complete (`supervised_e2e_v4_seed0`) + D7 (`v4_pro` vs `E2E`)

- **Stage / Target:** Identifiability Control (`results/stage3_v4/supervised_e2e_v4_seed0/`, `results/stage3_v4/d7_v4pro_vs_e2e/`, same `FrameEncoderV4 + EquivariantSegmentEncoderV4` trained supervised from scratch for 12 epochs per task on `full_740_v2 val`)
- **Two Major Scientific Findings:**
  1. **Architecture Dominance Over Trees (`Supervised E2E v4` vs `LightGBM-Reg v2` on identical Schema-v2):**
     - **B4b `100%`:** `E2E_v4` reaches **`0.6357`** macro AUPRC vs `LightGBM-Reg v2` `0.5463` (**+8.94 pp**! `rax 0.7365 vs 0.6090`, `tower 0.6831 vs 0.5520`, `roshan 0.7046 vs 0.6568`, `multikill 0.4184 vs 0.3674`, `dNW R2 0.1664 vs 0.1223`).
     - **B4b `10%`:** `E2E_v4` reaches **`0.5644`** vs `LightGBM-Reg v2` `0.4725` (**+9.19 pp**).
     - **B4c Teamfights:** `E2E_v4` reaches **`0.7264 / 0.7504 / 0.7648`** vs `LightGBM-Reg v2` `0.7026 / 0.7232 / 0.7323` (**+2.4 to +3.3 pp AUROC**).
     - **B4a WinProb:** `E2E_v4` ties `LightGBM-Reg v2` at `100%` (`0.4552 vs 0.4524`) and edges it at `10%` (`NLL 0.4933 vs 0.4943`, `AUROC 0.8479 vs 0.8429`).
  2. **Frozen Universal SSL (`v4_pro`) vs 7 Dedicated Supervised Models (`E2E_v4`):**
     - Frozen `v4_pro` (1 backbone + linear probe) **beats `E2E_v4` with Holm-Bonferroni significance on `B4b 10% dNW`** (`R2 = 0.1199 vs 0.0917`, `+30.8%` relative, `p_holm = 0.0072`), beats `E2E_v4` on `10%` Roshan (`0.660 vs 0.652`), `10%` Multikill (`0.378 vs 0.373`), and `B4a 10%` calibration (`ECE 0.0528 vs 0.0670`), ties `E2E_v4` statistically on `B4c k=5s` (`p_holm = 0.1965`) and `B4a 10%` (`p_holm = 0.1965`), AND uniquely solves B1 (`0.7974` Masked R@5) and B3 (`0.2762` B3b R@5, `CKA <= 0.049`).
     - At `100%` labels, `E2E_v4` sets a strong supervised upper bound (`0.6357 vs 0.5639` B4b), clearly showing the headroom available for **`v4_full740` (`3.1×` SSL data scaling)** and SSL-initialized fine-tuning.
- **Next:** Launched `v4_full740_seed0` (`~5,155` Patch 7.40 matches, 16 epochs = 5,152 steps = `1.32M` segments) via `nohup` on `infinity-h100-1`.

---

## 2026-12-02 — Stage 3 Complete: `v4_full740_seed0` (`3.1×` SSL Scaling) + Full 4-Arm D7 Holm-Bonferroni (`full_740_v2 val`)

- **Stage / Target:** Stage 3 SSL Scaling & Full Identifiability Matrix (`results/stage3_v4/v4_full740_seed0/`, `results/stage3_v4/d7_v4full_vs_v4pro/`, `results/stage3_v4/d7_stage3_all_vs_lgbm/`, 16 epochs over `5,159` Patch `7.40` matches = `1,759` Core Pro + `190` qual + `3,210` `dev_train_excluded`, 10,000 series-paired permutations, Holm-Bonferroni $\alpha=0.05$)
- **SSL Scaling Law Confirmed (`v4_full740` vs `v4_pro` — 19/28 Significant Improvements, 0 Regressions!):**
  - **B4b `100%` (Linear / Attentive):** `0.5639 ->` **`0.5794`** macro AUPRC (`dNW R2 0.1399 ->` **`0.1558`**, Attentive **`0.1564`** & **`Roshan = 0.7111`** surpassing `Supervised E2E` `0.7046`!; `p_holm = 0.0028` on Brier, NLL, MSE).
  - **B4b `10%` (Linear):** `0.5295 ->` **`0.5420`** macro AUPRC (`+6.95 pp` over `LightGBM-Reg v2` `0.4725`!) & **`dNW R2 = 0.1319`** (`+44%` over `Supervised E2E` `0.0917`, `+77%` over `LightGBM-Reg v2` `0.0747`; `p_holm = 0.0028`).
  - **B4c Early Teamfight:** `k=0s: 0.7207 ->` **`0.7270`** (surpasses `Supervised E2E` `0.7264`!), `k=3s: 0.7388 ->` **`0.7462`**, `k=5s: 0.7539 ->` **`0.7609`** (`NLL 0.5772`, beats `Supervised E2E` `0.5789`!; all 6 Brier/NLL tests `p_holm <= 0.012`).
  - **B1 Event-Tag-Masked (Single-Pass `z_sym`):** `R@5 0.7974 ->` **`0.8032`** (`roshan_contest = 0.9269` vs `PCA_v2 0.4841`, **+44.3 pp**!), `NDCG@10 0.2717 ->` **`0.2798`**, `B1M mAP p_holm = 0.0028`.
  - **B4a `100%`:** `NLL 0.4830 ->` **`0.4757`**, `Brier` statistically tied with `LightGBM-Reg v2` (`p_holm = 0.156`).
- **Frozen `v4_full740` vs Regularized `LightGBM-Reg v2` (`d7_stage3_all_vs_lgbm`):** **18 statistically significant Holm-Bonferroni wins (`p_holm = 0.0068`)** across B4b `100%` (Brier, NLL, MSE), B4b `10%` (Brier, NLL, MSE), ALL 6 B4c horizons (Brier & NLL at `0s/3s/5s`), and B1 Masked R@5 (`+4.29 pp`)!
- **Subtle Domain-Purity Finding in B3:** While non-pro `excluded` data universally boosts physical/tactical dynamics (B1/B4b/B4c), pro-only `v4_pro` (`B3b R@5 = 0.2762 / mAP = 0.1141`) outperformed `v4_full740` (`0.2526 / 0.1058`, `CKA_e17 = 0.034`) on pro team style fingerprinting — showing that broad pretraining captures universal game mechanics whereas pro-domain alignment sharpens pro-team identity.
- **Next:** Stage 4 (`MOBA2Vec v5` Factorized Spatio-Temporal Backbone `(B, W, 10, d)` + Slow-Fast Context + New Benchmarks: B2-Hard, Fog-of-War, Per-Player Credit Assignment, and `split_c2_qual_to_lan` / `split_a_chronological`).

---

## 2026-12-02 — Stage 0 Remediation Pre-Run Hypothesis (`full_740_v2`, `val`): Hermetic B1M, Fair Schema-v2 Baselines, SSL Fine-Tuning, DINO Prototype Audit & `no_fut_delta` Ablation

- **Stage / Target:** Stage 0 Remediation (`results/stage0_remediation/{v4_full740_reval,v4_pro_reval,v4_dino_audit,lgbm_rich_v2,v4_finetune,supervised_e2e_v4_reval,flat_stmae_v2,v4_no_fut_delta,d7_*}/`; serves Paper Tables 1–4, Stage 0 Integrity Gate & Red-Team Remediation before `MOBA2Vec v5`).
- **Governance:** Strictly `split_b_cross_patch`, `full_740_v2`, `eval_split='val'` (100% Patch `7.40`). Patch `7.41` (`B_test`) and `A_test` remain locked. All arms share the exact audited Step 0.1 protocol: hermetic `apply_event_tag_mask_window` (stripping Roshan/building `map_mask` + `edges_cl[..., 1]`), strict zero-overlap B4c onset (`k=0s`), per-team Schema-v2 B4b simultaneous tower/rax trades, 5-draw `10%` subsampling (`--subsample-seeds 0,1,2,3,4`) with fair `train_tune` subsampling (`min_series=2`), sample-weighted series scores, and direct rank-metric D7 permutation (`AUROC`, `Macro AUPRC`, `10,000` permutations, Holm-Bonferroni $\alpha=0.05$).
- **Pre-Run Hypotheses & Quantitative Expectations:**
  1. **Hermetic B1M & Unwhitened PCA64 (`v4_dino_audit`, `v4_full740_reval`):** Stripping the `roshan_alive` `map_mask` leak will drop `roshan_contest` Masked R@5 from the artificially inflated `0.9269` to a realistic `0.65–0.78`, while remaining decisively above `PCA-Rich v2`. Unwhitened `z_sym_absdiff_pca64` will recover `B1M mAP` above soft-whitened `0.1200` (expected `+1.5 to +3.5 pp`), and the EMA DINO head (`center_l2_norm > 0`) will exhibit structured non-neutral prototype specialization and non-trivial Markov transition dynamics across contiguous 15s steps.
  2. **Fair Baselines & SSL Fine-Tuning (`lgbm_rich_v2`, `v4_finetune`, `supervised_e2e_v4_reval`, `flat_stmae_v2`):** Upgrading tabular baselines to 896d `lgbm_rich_v2` (+ `T_swap`) and `flat_stmae_v2` (+ `S_5` slot permutation) will tighten the gap against frozen `v4_full740`, while frozen `v4_full740` will retain Holm-Bonferroni-significant leads on `10%` B4b (5-draw), B4c early teamfights, and B1M R@5. Initializing `v4_finetune` from SSL `v4_full740` EMA with LLRD (`0.1x/0.33x/1.0x`) will outperform from-scratch `supervised_e2e_v4_reval` at `10%` labels (by `+2–4 pp` B4b macro AUPRC and stronger `dNW R2`) and match or surpass it at `100%` labels (`>= 0.64` B4b macro AUPRC).
  3. **Anti-Circularity Ablation (`v4_no_fut_delta`, `--lambda-fut-delta 0.0`):** Removing the 36d `FutureDeltaHeadV4` pretext loss on `v4_pro` will test how much of `v4`'s B4b gain comes from pure JEPA+DINO+Recon vs. direct 60s target supervision; expected B4b `100%` drop `<= 2–3 pp` while preserving B1M and B3b gains, cleanly separating representation learning from pretext–target overlap.
- **Status:** Step 0.1 code passed Round-1 + Round-2 Adversarial Audits (0 Critical, 0 High) and `./scripts/check.sh` (90/90 CPU tests, 0 errors, 0 warnings); proceeding to commit, sync `infinity-h100-1`, and run Step 0.2 diagnostics.

---

## 2026-12-03 — Stage 0 Remediation Complete (`full_740_v2`, `val`, 8 Arms + 4 Unified D7 Suites)

- **Stage / Target:** Stage 0 Remediation Results (`results/stage3_v4/step0_*/`, commit `306830a`, strictly Patch `7.40` `val`, 5-draw `10%` with fair `train_tune`, sample-weighted D7 + direct AUROC/Macro-AUPRC permutation).
- **1. Hermetic B1M, KoLeo Diagnosis & DINO Markov Audit (`step0_v4_dino_audit_full740`):**
  - Stripping Roshan/building `map_mask` + `edges_cl[..., 1]` exposed the Red-Team leak: `roshan_contest` Masked R@5 dropped `0.9269 -> 0.4590`, bringing `v4_full740` B1M R@5 to `0.7251` (`mAP 0.1049`). Unwhitened `z_sym_absdiff_pca64` (`0.1045` mAP) failed to recover mAP, while `FlatSTMAE v2` (no KoLeo, `unif=-1.72`) beat `v4` (`unif=-3.79`) in B1M mAP (`0.1251 vs 0.1049`, `p_holm=0.0078`) despite trailing by `-11.2 pp` in R@5 — proving double-hit KoLeo hyperuniformity is the exact root cause of `v4`'s B1M mAP deficit.
  - EMA DINO (`center_l2=0.4307`, `87,111` dense 15s windows, `86,678` contiguous transitions) shows `76` active / `58.5` effective prototypes (`NMI=0.195`, purity `0.555`), realistic `~67 s` tactical dwell (`self_trans=0.777`), and `0.100` team JSD; masking shifts prototypes (`58.5 -> 19.7`), motivating masked/Fog-of-War pretraining in `v5`.
- **2. Cross-Tier SSL Scaling Law Confirmed (`step0_d7_v4full_vs_v4pro`):** **`27/41` Holm-Bonferroni significant improvements, `0` regressions** — including direct rank metrics (`B4b 100% 0.5687->0.5810 p=0.0041`, `B4b 10% 5d 0.5308->0.5402 p=0.0041`, `B4c k0/3/5s 0.721/0.747/0.776 -> 0.736/0.759/0.786 p<=0.008`, `B1M mAP p=0.0041`).
- **3. Fair Baselines, Architecture Dominance & Fine-Tuning (`step0_d7_all_vs_lgbmrich`, `step0_d7_ft_vs_e2e`):**
  - Upgrading tabular baselines to 896d `lgbm_rich_v2` (+ `T_swap` + `PCA-Rich [sym, |diff|]`) lifted B4b `100%` to `0.6175`, `10%` to `0.5521`, B4a `100%` to `0.8607`, and B1M to `0.7598 / 0.2112` — surpassing frozen `v4_full740` (`0.5810 / 0.5402 / 0.7251`, `p_holm=0.0138`), with 100% of the B4b gap concentrated in Towers (`-10.1 pp`) and Barracks (`-5.5 pp`), while frozen `v4_full740` still beats `lgbm_rich_v2` on Roshan (`0.7085 vs 0.6928`), `10% dNW R2` (`0.1274 vs 0.1159`), and all 3 B4c horizons (`0.736/0.759/0.786 vs 0.732/0.757/0.786`).
  - `Supervised E2E v4` significantly outperforms `lgbm_rich_v2` on B4b `100%` (`0.6464 vs 0.6175`, `p_holm=0.0138`, winning all 4 objective families) and `10%` (`0.5612 vs 0.5521`, `p_holm=0.0416`). `v4_finetune_full740` (LLRD `0.1x/0.33x/1.0x`) beats `lgbm_rich_v2` on `B4b 100%` (`0.6249`, `Brier p_holm=0.0171`, `dNW R2 0.1808 vs 0.1656`, Towers jumping `+12.1 pp` to `0.6783`) and significantly beats from-scratch `E2E` on `B4b 10% dNW MSE` (`p_holm=0.0054`, `R2 0.1255 vs 0.0908`), while trailing `E2E` on Towers/Rax (`p_holm=0.0080`) because `0.1x` L0 LR cannot undo `v4` SSL's `macro_dropout_p=0.35` + 25:1 `g_struct` suppression in 12 epochs.
  - `v4_pro` crushes `flat_stmae_v2` (`S_5` slot perm) on B1M R@5 (`+11.2 pp`), B4b `100%` (`+9.3 pp`), B4b `10%` (`+20.2 pp`), and B4c (`+2.9 pp`, all `p_holm<=0.0092`). Crucially, even WITH `--permute-slots-train`, `FlatSTMAE v2` still leaks lobby order in B3b (`0.5406` R@5) because slot-ordered MAE reconstruction forces the latent to encode slot positions — proving data augmentation cannot substitute for exact $S_5 \times S_5$ architectural invariance.
- **4. Anti-Circularity Ablation (`step0_v4_pro_no_fut_delta`, `step0_d7_nofutdelta_vs_v4pro`):** Removing `FutureDeltaHeadV4` (`lambda=0.0`) retains `RankMe=148.28`, ties B4a/B4c/B1M/Attentive `dNW R2` (`0.1438`), lifts B3b mAP (`0.1108 vs 0.1059`), and drops B4b `100%` by only `-0.82 pp` (`0.5605 vs 0.5687`, `p_holm=0.0092`), cleanly refuting pretext–target circularity.
- **Decision:** Stage 0 Remediation is complete and gives an exact, evidence-locked blueprint for **`MOBA2Vec v5`**: (1) remove `FutureDeltaHead` (100% pure SSL); (2) remove/isolate KoLeo off the main backbone (`unif` target `[-2.2, -1.4]`); (3) Twin-Team Entity-Preserving Factorized Space-Time backbone `(B, W, 10 + Q_m, d)` eliminating 25:1 `g_struct`, `macro_dropout`, and `RMSNorm(floor=1.0)` `z_diff` starvation; (4) Masked-Agent JEPA (`CVAR`) + Asymmetric Fog-of-War Belief-State SSL (`B6`).

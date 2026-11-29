# Methodological & Engineering Decisions

Short numbered records explaining *why* key choices were made, so we do not re-litigate past decisions or lose rationale when answering reviewers. Any change to a frozen decision requires a new `D<n>` record.

## D1 — Zero-Leakage Splits, `series_group_id`, and 7.40-Only Development (2026-11-29)
- **Choice:** Define `series_group_id = str(series_id)` if `series_id > 0` else `f"solo_{match_id}"`; drop series crossing split boundaries or the 48 h embargo (including `series_id=1078440` crossing `7.40 -> 7.41`); run all development and ablations (Stages 1A–3) strictly on Patch `7.40` (`B_train` / `B_val`), keeping Patch `7.41` (`B_test`) and `A_test` locked behind `allow_test=True` until `v1.0-freeze`; classify `leagueid` into 4 explicit tiers (`tier1_lan`, `tier2_pro`, `open_national_qualifier`, `excluded`). Frozen manifest SHA-256: `f13c465f63d563b7ade78d6257469a610f0cdb53f64fc02031d70ee96dfcc91a`.
- **Why:** Direct audit of `matches.csv` showed that `7.40 -> 7.41` occurs on `2026-03-24 07:10:53 UTC` (which would have placed a multi-patch `A_val` inside `B_test`, causing design leakage), that `series_id == 0` groups unrelated matches across months, and that `tier=professional` includes lopsided national qualifiers (`Road to ENC 2026`). Developing on `7.40` keeps cross-patch evaluation airtight and doubles iteration speed on the H100.

## D2 — Two-Clock PAVA Pause Alignment, Coordinate Scaling, and $\mathcal{T}_{180}$ Symmetry (2026-11-29)
- **Choice:** Align demo-tick and game-clock streams via `CHAT_MESSAGE_PAUSED` segments, death-counter anchors, and PAVA isotonic regression, enforcing $|\Delta t_{\text{death}}| \le 1\text{ s}$ (quarantining failures to `quarantine_matches.csv`); unify coordinates via `(u - 16384) / 8192` clipped to `[-1, 1]^2`; use central inversion $\mathcal{T}_{180}(\tilde{x}, \tilde{y}) = (-\tilde{x}, -\tilde{y})$ as the canonical Radiant$\leftrightarrow$Dire swap operator $\mathcal{T}_{\text{swap}}$.
- **Why:** ~15–20% of pro replays contain pauses that desynchronize clocks and risk future leakage in 1 Hz online tasks. Unlike anti-diagonal reflection $\mathcal{T}_{\text{anti}}$, $\mathcal{T}_{180}$ preserves lane and objective semantics (Safe$\leftrightarrow$Safe, Offlane$\leftrightarrow$Offlane, Roshan pits); local terrain asymmetries are tested via explicit ablation.

## D3 — Sharded `.npy` Memmap Storage & Pure-PyTorch Minimal Dependencies (2026-11-29)
- **Choice:** Store preprocessed 1 Hz `float16` tensors as sharded `.npy` files (~256 matches/shard, read via `np.lib.format.open_memmap`) + `index.json` in `MOBA2VEC_STORAGE_ROOT`, computing geometric hero-hero edges on-the-fly on GPU; save checkpoints and Stage-2 segment embeddings in immutable `.safetensors`; implement exact retrieval (`torch.mm().topk`), Sinkhorn OT, Soft-DTW, Skip-Gram, and SDPA in pure PyTorch instead of adding `faiss`, `POT`, `gensim`, `zarr`, `h5py`, `flash-attn`, `catboost`, `pandas`, or `pyg`.
- **Why:** Eliminates dependency conflicts (Python 3.12 / NumPy 2 / CUDA 12 / ARM64) and `basedpyright --warnings` noise, ensures fork-safe $O(1)$ random window slicing across DataLoader workers (fitting `pro_v1` in H100 RAM page cache), and lets laptop (`dev_v1`) and H100 (`pro_v1`/`full_v1`) run identical code.

## D4 — Centralized Feature Contract (`schema.py`) & Hero-Agnostic Default (2026-11-29)
- **Choice:** Centralize all feature channel offsets (`hero 64d`, `map 12d`, `global 24d`), $\mathcal{T}_{\text{swap}}$ sign flips, and B1 *Event-Tag-Masked* zeroed indices in `src/moba2vec/schema.py`; omit `hero_id` in default SSL pretraining (testing Hero-Aware FiLM and Late Fusion in Ablation 3); include explicit missingness flags for the ~20% positionless `creepdeath` events and never use the zeroed `StartingPosition` field.
- **Why:** A single schema contract eliminates silent index bugs across ETL, augmentations, ablations, and anti-circularity masking; Hero-Agnostic pretraining prevents draft shortcuts and maximizes cross-patch transfer.

## D5 — Frozen B1 Archetypes & Dual-Mode Anti-Circularity Protocol (2026-11-29)
- **Choice:** Freeze the deterministic extraction rules for the 6 tactical archetypes (30 s windows, 5:1 neutral distractors, excluding same `match_id`/`series_group_id`) and the Event-Tag-Masked channel list before any model training; mandate side-by-side reporting of *Full-Stream* and *Event-Tag-Masked* in every B1 table.
- **Why:** Prevents post-hoc label hacking and proves that retrieval captures genuine spatiotemporal geometry rather than reading discrete event flags (`SMOKE_ACTIVATED`, `ROSHAN_KILL`, `AEGIS`, `GLYPH_USED`).

## D6 — Fast-Fail Stage 1.5 Gate & Strict Online Causality in B4 (2026-11-29)
- **Choice:** Insert a Stage 1.5 proof-of-life gate (MOBA2Vec Levels 0+1, seed 0 on `B_val`) after minimal Stage 1A baselines (Confounders, LightGBM 1 Hz/1/60 Hz, Flat ST-MAE) before building Level 2 or secondary baselines; enforce strict causal masking ($t' \le t_{\text{query}}$) and ban total-duration features ($t_k/T$) in all B4 online probes.
- **Why:** Prevents multi-week scope creep before validating the core representation hypothesis and eliminates subtle future leakage in Win Probability and Short-Horizon VAEP.

## D7 — Series-Level Inference & Automated Table Generation (2026-11-29)
- **Choice:** Compute all 95% CIs via Cluster Bootstrap stratified by `series_group_id` ($B=2{,}000$) with paired permutation tests and Holm-Bonferroni ($\alpha=0.05$) across 3 SSL seeds and 5 probe/GBDT seeds; generate all Markdown and LaTeX tables in `paper/tables/` exclusively via `scripts/report.py` from `results/<stage>/<run>/*.json`.
- **Why:** Tick/segment-level tests wildly inflate significance due to within-series autocorrelation, and automated reporting eliminates manual transcription errors.

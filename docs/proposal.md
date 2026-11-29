# Research Proposal: MOBA2Vec

**Working Title:** *MOBA2Vec: Hierarchical Self-Supervised Spatiotemporal Representation Learning for Tactical Retrieval and Valuation in Professional Dota 2*

**Target Venues:** ACM SIGKDD (ADS / Research Track), ECML-PKDD (ADS Track + MLSA Workshop); extended journal or benchmark spin-offs: IEEE Transactions on Games, NeurIPS Datasets & Benchmarks.

---

## 1. Problem Statement & Research Gap

Modern traditional Sports Analytics has moved from post-match summaries to continuous spatiotemporal valuation (xT, Pitch Control, VAEP, EPV), tactical retrieval (`play2vec`), and self-supervised foundational representations (`baller2vec`, `RisingBALLER`, `player2vec`). In contrast, MOBA / Dota 2 analytics remains dominated by single-task supervised models trained on static drafts or coarse 1/60 Hz API aggregates.

This project leverages the *Dota 2 Pro Replays: Full Event Dumps (7.41 + 7.40)* corpus (15,019 league matches from `2025-12-15` to `2026-08-10`; 4,946 `tier=professional` and 10,073 `tier=excluded`; 7,821 patch `7.40` and 7,198 patch `7.41`): 1 Hz hero states (10 heroes, coordinates + 79 counters), full combat logs (~73k events/match with real `MODIFIER_ADD`/`REMOVE` CC intervals and `isVisibleRadiant`/`isVisibleDire` flags), ward lifecycles, geolocated creep/neutral deaths, building/Roshan HP timelines, runes, pings, and strategic chat events.

**Research Gap:** No hierarchical, multimodal, self-supervised representation learning framework exists for full-telemetry MOBA replays that jointly enables: (a) zero-shot tactical moment and match retrieval free of trivial draft/event-tag shortcuts; (b) confounder-controlled team style modeling and cross-patch robustness (`7.40 -> 7.41`); and (c) universal transfer via frozen linear probing to core Sports Analytics tasks (1 Hz Win Probability, Short-Horizon VAEP, and teamfight prediction).

---

## 2. Research Questions

- **RQ1 (Multi-Scale Tactical Retrieval):** Do hierarchical self-supervised spatiotemporal embeddings (MOBA2Vec) outperform API aggregates, classical trajectory/event methods, and flat neural baselines on tactical moment retrieval (including under *Event-Tag-Masked* evaluation), noise robustness, and match retrieval?
- **RQ2 (Universal Sports Analytics Transfer):** Do frozen MOBA2Vec representations transfer effectively via linear probing to 1 Hz Win Probability, Short-Horizon VAEP ($\Delta t = 60\text{ s}$), and early teamfight prediction — matching or outperforming strong GBDTs and supervised models trained from scratch, especially in low-label regimes (1%–10%)?
- **RQ3 (Team Identity & Cross-Patch Generalization):** Does the latent space capture confounder-controlled team style ($\text{Jaccard}_{\text{hero}} \le 0.2$, matched duration and outcome) and retain superior zero/few-shot transfer across the `7.40 -> 7.41` meta shift?
- **RQ4 (Value of Full Telemetry & Inductive Biases):** What is the marginal contribution of 1 Hz vs. 1/60 Hz granularity, multimodal streams, Hero-Agnostic pretraining, $S_5 \times S_5$ hierarchy, $\mathcal{T}_{180}$ symmetry, and hybrid ST-JEPA + InfoNCE + VICReg pretraining?

---

## 3. Architecture & Self-Supervised Formulation

### 3.1 Canonical Preprocessing
- **Two-Clock Pause Alignment:** Demo-tick streams (`st`, `ward`, `unit`, `rune`, `creepdeath`) and game-clock streams (`cl`, `chatevent`) diverge during pauses (~15–20% of pro games). We reconstruct the monotone step offset $\hat{\Omega}(t_{\text{tick}})$ via `CHAT_MESSAGE_PAUSED` segments, death-counter anchors (`DOTA_COMBATLOG_DEATH` vs. `st.Deaths`), and isotonic regression (PAVA), auditing $|\Delta t_{\text{death}}| \le 1\text{ s}$ on 100% of accepted matches.
- **Coordinate Unification:** Entity streams (`[0, 32768]^2`) are shifted by `-16384` to match origin-centered `ping`/`cl` coordinates and scaled by `S_map = 8192` into `[-1, 1]^2`.
- **Radiant $\leftrightarrow$ Dire Almost-Symmetry ($\mathcal{T}_{180}$):** Central inversion $(\tilde{x}, \tilde{y}) \mapsto (-\tilde{x}, -\tilde{y})$ swaps sides while preserving lane semantics (Safe $\leftrightarrow$ Safe, Offlane $\leftrightarrow$ Offlane, Mid $\leftrightarrow$ Mid, Tormentor $\leftrightarrow$ Tormentor, Roshan Pit Top-Left $\leftrightarrow$ Bottom-Right), unlike anti-diagonal reflection $\mathcal{T}_{\text{anti}}$.
- **1 Hz Multimodal Graph Tensor (`float16`, sharded `.npy` memmap):** 10 hero nodes (`64d`: kinematics, vitals, economy + intra-team shares, 11 real CC channels, 1 s combat aggregates, 4 honest visibility proxies), up to 48 map entity tokens (`12d`: structures, active wards, 3 lane wave-equilibrium tokens with missingness flags, runes, recent farm/ping centroids), sparse combat edges (`10x10x4`), and global context (`24d`). Default pretraining is **Hero-Agnostic** (no `hero_id`) to prevent draft shortcuts; **Hero-Aware** is tested in Ablation 3.

### 3.2 Three-Level Hierarchical Encoder (`MOBA2Vec-Base`, ~23.5M params)
1. **Level 0 — Frame Encoder (`L0=3, d=256, H=8`):** $S_5 \times S_5$ permutation-invariant Graph/Set Transformer with $\mathcal{T}_{180}$-invariant edge-biased hero-hero self-attention (geometric edges computed on-the-fly on GPU), hero-to-map cross-attention, and Dual-Team PMA producing equivariant symmetric/directional readout $\mathbf{f}_t^{\text{sym}} = \frac{1}{2}(\mathbf{r}_R + \mathbf{r}_D)$ and $\mathbf{f}_t^{\text{diff}} = \mathbf{r}_R - \mathbf{r}_D$.
2. **Level 1 — Segment Encoder (`L1=4, d_z=384, H=8`):** 30 s sliding windows (15 s stride) through a 1D ConvStem, Temporal Transformer with RoPE (strictly causal mask for B4 online tasks), and Attentive Pooling $\to$ Play Embedding $\mathbf{z}_k$.
3. **Level 2 — Match Encoder (`L2=4, d_M=384, H=8`):** Match Transformer over $[\mathbf{z}_1, \dots, \mathbf{z}_M]$ ($M \le 400$) with absolute/relative time encoding (post-match B3 only) and Multi-Query Pooling ($Q=4$) $\to$ Match Embedding $\mathbf{Z}_m$. Coarse-to-fine match retrieval combines exact GPU cosine search (`torch.mm`) with Soft-DTW (primary) and Sinkhorn OT (appendix) over latent trajectories.

### 3.3 Hybrid Self-Supervised Pretraining (2 Stages)
$$\mathcal{L}_{\text{SSL}} = \mathcal{L}_{\text{ST-JEPA}} + \lambda_{\text{nce}}\mathcal{L}_{\text{InfoNCE}} + \lambda_{\text{vc}}\mathcal{L}_{\text{VC}} \quad (\lambda_{\text{nce}}=0.5,\; \lambda_{\text{vc}}=0.05).$$
- **ST-JEPA:** contiguous temporal block masking (40–50%) predicted in normalized latent space against an EMA target encoder (`stop_gradient`).
- **Tactical InfoNCE:** temporal jitter ($\pm 3\text{ s}$), spatial jitter ($\sigma = 0.015$), map/event dropout ($p=0.15$), paired $\mathcal{T}_{\text{swap}}$ ($p=0.5$), in-match hard negatives ($|t_i - t_j| \ge 120\text{ s}$), and false-negative masking ($|t_i - t_j| < 60\text{ s}$).
- **VICReg Variance-Covariance Regularization:** prevents dimensional collapse across all ablations (monitored via `RankMe` and `Alignment & Uniformity`).

---

## 4. Zero-Leakage Splits & Staged Experimental Roadmap

### 4.1 7.40-Only Development Protocol
Inspection of `matches.csv` revealed that the `7.40 -> 7.41` patch transition occurs at `2026-03-24 07:10:53 UTC`, that `series_id == 0` groups unrelated matches, and that `tier=professional` contains lopsided national qualifiers (`Road to ENC 2026`). Therefore:
- Every match receives `series_group_id = str(series_id)` if `series_id > 0` else `f"solo_{match_id}"`, and an audited 4-class league taxonomy (`tier1_lan`, `tier2_pro`, `open_national_qualifier`, `excluded`).
- **Development (Stages 1A–3)** runs exclusively on **Patch `7.40` (`B_train` / `B_val`)** with a 48 h embargo and zero `series_group_id` overlap.
- **Locked Confirmation (Stage 4)** opens **`B_test` (`7.41`)** and **`A_test` (`2026-06-28..2026-08-10`)** only after `git tag v1.0-freeze` via `allow_test=True` + `--confirm-frozen-eval` (audited in `results/test_access_audit.log`).

### 4.2 Staged Roadmap (Fast-Fail & Core vs. Stretch)
- **Stage 0 (Integrity Gate — `Table 0`):** Frozen `splits_manifest.json` (0% leakage), PAVA audit ($|\Delta t_{\text{death}}| \le 1\text{ s}$), sharded `.npy` ETL (`dev_v1`, `pro_v1`), exact $S_5\times S_5$ and $\mathcal{T}_{180}$ tests, strict causality test, and H100 GPU I/O (`data_wait_pct < 15%`) + VRAM (`< 65 GB`) + bitwise repeatability gate.
- **Stage 1A (Core Reference Baselines on `B_val`):** Confounders (Draft-Only, Economy-Only, Duration+Score), LightGBM (1 Hz vs. 1/60 Hz), and Flat Non-Hierarchical ST-MAE.
- **Stage 1.5 (Fast-Fail MVP Gate — MOBA2Vec Levels 0+1, seed 0 on `B_val`):** Must pass healthy `RankMe` ($\ge 0.25\,d_z$), beat Flat ST-MAE and Confounders on **B1 Event-Tag-Masked**, and match/beat LightGBM 1 Hz on **B4 low-label (10%)** before investing in Level 2 or extra baselines.
- **Stage 2 (Full System & Remaining Core Baselines on `B_val`):** Add Level 2 (Match Transformer + Soft-DTW) and remaining Core baselines (Action2Vec/FastDTW, Play2vec-Dota, Supervised E2E upper bound).
- **Stage 3 (5 Core Ablations on `B_val` — `Table 4`):** (1) 1 Hz vs. 1/60 Hz; (2) Modalities (`st`, `cl`, `st+cl`, full); (3) Hero-Agnostic vs. Hero-Aware; (4) Hierarchy + $S_5\times S_5$ + Causal vs. Bidirectional; (5) SSL objective (InfoNCE / ST-JEPA / Hybrid+VICReg) + $\mathcal{T}_{180}$ vs. $\mathcal{T}_{\text{anti}}$.
- **Stage 4 (Locked Multi-Seed Confirmation — `Tables 1–4`, `Figures 2–5`):** Freeze `v1.0-freeze`, run 3 SSL seeds / 5 probe seeds on `A_test` and `B_test` (`7.41`) with `series_group_id` Cluster Bootstrap ($B=2{,}000$) and Holm-Bonferroni tests.
- **Stretch / Appendix (decoupled from critical path):** Ablation 6 (`excluded` 15k pretraining), Ablation 7 (no-PAVA / missingness), Split C (`Cross-Tier`), Sinkhorn OT vs. Soft-DTW comparison, B3c Roster-Shuffle sensitivity, and blind 2AFC human audit.

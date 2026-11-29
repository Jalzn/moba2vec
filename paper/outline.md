# Paper Outline & Artifact Compass

Every experiment run must map to a planned table, figure, or stage gate below.

## Working Title
*MOBA2Vec: Hierarchical Self-Supervised Spatiotemporal Representation Learning for Tactical Retrieval and Valuation in Professional Dota 2*

## Planned Figures
- **Figure 1 (`stage0` — Architecture & Domain Geometry):** Three-level hierarchical encoder (Level 0 $S_5 \times S_5$ Frame Graph/Set Transformer $\to$ Level 1 RoPE Segment Transformer $\to$ Level 2 Match Transformer + Soft-DTW), accompanied by visual panels of $\mathcal{T}_{180}$ vs. $\mathcal{T}_{\text{anti}}$ on the Dota 2 map and PAVA step-function pause alignment.
- **Figure 2 (`stage2` / `stage4` — Label Efficiency & Cross-Patch Transfer, RQ2/RQ3):** Side-by-side curves with 95% `series_group_id` Cluster Bootstrap bands: (a) B4b Short-Horizon VAEP / B4a Win Prob across `{1%, 5%, 10%, 25%, 100%}` labels; (b) Split B `7.40 -> 7.41` zero-shot and few-shot adaptation (`0%, 1%, 5%, 10%, 25%`).
- **Figure 3 (`stage2` / `stage3` / `stage4` — Perturbation Robustness & Latent Health, RQ1/RQ4):** (a) B2 degradation curves (Recall@5 vs. downsampling, spatial jitter, modality dropout) comparing MOBA2Vec, Play2vec-Dota, and Flat ST-MAE; (b) SSL diagnostics (`RankMe` and `Alignment vs. Uniformity`) across InfoNCE, ST-JEPA, and Hybrid+VICReg.
- **Figure 4 (`stage4` — Meta Drift & Live 1 Hz Valuation, RQ2/RQ3):** (a) Duration-residualized 2D match embedding projection showing `7.40 -> 7.41` drift and Tier-1 team clusters; (b) 1 Hz Win Prob + Short-Horizon VAEP timeline on a Tier-1 LAN match (*EWC 2026*) with annotated smoke ganks and Roshan contests.
- **Figure 5 (`stage4` — Qualitative Tactical Retrieval Case Studies, RQ1):** 2–3 minimap triads (*Query* vs. Top-1 MOBA2Vec vs. Top-1 Draft/Economy confounder) under **Event-Tag-Masked** mode across disjoint drafts ($\text{Jaccard} \le 0.2$) and series, plus 1 honest failure case.

## Planned Core Tables (auto-generated into `paper/tables/`)
- **Table 0 (`stage0` — Integrity Gate, Appendix A / Section 4.1 summary):** Corpus statistics (`7.40`/`7.41`, 4-class league taxonomy, pause rate), PAVA alignment error ($|\Delta t_{\text{death}}|$ p99/max), 0% leakage audit, exact $S_5 \times S_5$ invariance ($< 10^{-5}$), $\mathcal{T}_{180}$ equivariance, and H100 I/O + bitwise repeatability checks.
- **Table 1 (`stage1a` / `stage1.5` / `stage2` / `stage4` — RQ1, B1 + B2):** All baselines (Confounders, LightGBM/PCA, Action2Vec/FastDTW, Play2vec-Dota, Flat ST-MAE) vs. MOBA2Vec on locked test: **B1 Full-Stream** (mAP, R@5, NDCG@10) | **B1 Event-Tag-Masked** (mAP, R@5, NDCG@10) | **B2 Robustness** (degradation AUC, high-severity R@5).
- **Table 2 (`stage1a` / `stage1.5` / `stage2` / `stage4` — RQ2, B4a/b/c):** Frozen linear probing at 100% and 10% labels vs. Confounders, LightGBM 1/60 Hz, LightGBM 1 Hz, Flat ST-MAE, and Supervised E2E upper bound on: **B4a Win Prob** (Log-Loss, Brier, ECE) | **B4b Short-Horizon VAEP** (AUPRC, $\Delta\text{NW}$ RMSE) | **B4c Teamfight** ($k=3\text{ s}$: AUROC, Macro-F1).
- **Table 3 (`stage2` / `stage4` — RQ3, B3 + B5a):** Panel A (Split A test): B3a Cross-Series, **B3b Confounder-Controlled** ($\text{Jaccard} \le 0.2$, $|\Delta T| \le 300\text{ s}$, same outcome), and **Linear CKA** vs. Draft/Economy confounders. Panel B (Split B `7.40 -> 7.41` test): zero-shot and 10% few-shot transfer on B1-Masked & B4b VAEP + Relative Transfer Retention (RTR).
- **Table 4 (`stage3` on `B_val` + key confirmations in `stage4` — RQ4):** 5 Core Ablations (1 Hz vs. 1/60 Hz; Modalities; Hero-Agnostic vs. Hero-Aware; Hierarchy/$S_5\times S_5$/Causal; SSL loss + $\mathcal{T}_{180}$ vs. $\mathcal{T}_{\text{anti}}$) $\times$ 4 summary columns (**B1-Masked mAP**, **B3b mAP**, **B4b VAEP AUPRC**, **RankMe**).

## Stretch / Appendix Tables (explicitly decoupled from critical path)
- **Table A1:** Ablation 6 (`excluded` 15k pretraining: uniform vs. filtered/reweighted) & Ablation 7 (no-PAVA / `creepdeath` missingness).
- **Table A2:** Split C (Cross-Tier) + league-tier stratification (`tier1_lan` vs. `all_pro` with `open_national_qualifier`).
- **Table A3:** Match re-ranking comparison (FAISS/cosine vs. Soft-DTW vs. Sinkhorn OT) + latency and VRAM footprint.
- **Table A4:** B3c Roster-Shuffle sensitivity, B3d macro clustering, and optional blind 2AFC human audit.

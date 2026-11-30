#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures directly from archived results/ JSONs."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from moba2vec.config import read_json  # noqa: E402

# Colorblind-safe publication palette (Okabe-Ito inspired)
C_MOBA = "#0072B2"  # Strong blue (MOBA2Vec v3)
C_FLAT = "#D55E00"  # Vermillion (FlatSTMAE)
C_LGBM1 = "#009E73"  # Bluish green (LightGBM 1 Hz)
C_LGBM60 = "#E69F00"  # Orange (LightGBM 1/60 Hz)
C_ECON = "#7F7F7F"  # Neutral gray (Economy-Only)
C_V2 = "#CC79A7"  # Reddish purple (v2 negative diagnostic)
C_V1 = "#56B4E9"  # Sky blue (v1 MVP)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def _m(obj: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], obj) if isinstance(obj, Mapping) else {}


def _f(obj: object) -> float:
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return float(obj)
    return float("nan")


def _ci(obj: object) -> tuple[float, float]:
    if isinstance(obj, list) and len(obj) == 2:
        return _f(obj[0]), _f(obj[1])
    return 0.0, 0.0


def _load(results_root: Path, rel: str) -> dict[str, object]:
    return read_json(results_root / rel)


def make_fig1_cross_patch(results_root: Path, out_dir: Path) -> Path:
    """Figure 1: Stage 4 locked Patch 7.41 zero-shot cross-patch headline results."""
    moba = _load(results_root, "stage4_patch741/moba2vec_v3_patch741_seed0/summary.json")
    flat = _load(results_root, "stage4_patch741/flat_stmae_patch741_seed0/summary.json")
    lgb1 = _load(results_root, "stage4_patch741/lgbm_1hz_patch741_seed0/summary.json")
    lgb60 = _load(results_root, "stage4_patch741/lgbm_60s_patch741_seed0/summary.json")
    econ = _m(
        _m(
            _load(results_root, "stage4_patch741/confounders_patch741_seed0/summary.json")[
                "confounders"
            ]
        )["economy_only"]
    )

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.95))

    # (a) B4a 10%-label NLL & ECE on Patch 7.41
    ax = axes[0]
    models_a = [
        "MOBA2Vec\nv3 (Frozen)",
        "FlatSTMAE\n(Frozen)",
        "LGBM\n1 Hz (Sup.)",
        "LGBM\n1/60 Hz",
    ]
    recs_a = [moba, flat, lgb1, lgb60]
    nlls = [_f(_m(_m(r["b4a_winprob"])["frac_010"])["log_loss"]) for r in recs_a]
    eces = [_f(_m(_m(r["b4a_winprob"])["frac_010"])["ece"]) for r in recs_a]
    x = np.arange(len(models_a))
    w = 0.36
    b1 = ax.bar(
        x - w / 2,
        nlls,
        width=w,
        color=[C_MOBA, C_FLAT, C_LGBM1, C_LGBM60],
        label="Log-Loss (NLL)",
        edgecolor="black",
        linewidth=0.5,
    )
    b2 = ax.bar(
        x + w / 2,
        eces,
        width=w,
        color=[C_MOBA, C_FLAT, C_LGBM1, C_LGBM60],
        alpha=0.45,
        hatch="///",
        label="ECE (Calibration)",
        edgecolor="black",
        linewidth=0.5,
    )
    for bar, val in zip(b1, nlls, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.014,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            fontweight="bold",
        )
    for bar, val in zip(b2, eces, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.014,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.4,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models_a, fontsize=6.9)
    ax.set_ylabel("Error (lower is better)")
    ax.set_ylim(0.0, 0.74)
    ax.set_title("(a) B4a WinProb (10% Labels, Patch 7.41)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2, fontsize=6.5)

    # (b) B4c Early Teamfight Outcome across k = 0s, 3s, 5s
    ax = axes[1]
    ks = [0, 3, 5]
    series_b = [
        ("MOBA2Vec v3 (Frozen)", moba, C_MOBA, "o", "-", 2.2),
        ("FlatSTMAE (Frozen)", flat, C_FLAT, "s", "--", 1.7),
        ("LGBM 1 Hz (Sup.)", lgb1, C_LGBM1, "^", "-.", 1.7),
        ("LGBM 1/60 Hz (Sup.)", lgb60, C_LGBM60, "D", ":", 1.7),
    ]
    for lbl, rec, col, mk, ls, lw in series_b:
        b4c = _m(rec["b4c_teamfight"])
        ys = [_f(_m(b4c[f"k_{k}s"])["auroc"]) for k in ks]
        ax.plot(ks, ys, marker=mk, linestyle=ls, linewidth=lw, color=col, label=lbl, markersize=5)
        if lbl.startswith("MOBA2Vec"):
            for k, yv in zip(ks, ys, strict=True):
                ax.annotate(
                    f"{yv:.3f}",
                    (k, yv),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=6.8,
                    fontweight="bold",
                    color=C_MOBA,
                )
    ax.axhline(
        _f(_m(_m(econ["b4c_teamfight"])["k_5s"])["auroc"]),
        color=C_ECON,
        linestyle=":",
        linewidth=1.1,
        label="Economy-Only (k=5s)",
    )
    ax.set_xticks(ks)
    ax.set_xticklabels(["k = 0 s", "k = 3 s", "k = 5 s"])
    ax.set_ylabel("AUROC (higher is better)")
    ax.set_ylim(0.665, 0.775)
    ax.set_title("(b) B4c Early Teamfight Outcome (Patch 7.41)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.8)

    # (c) B1 Dual-Mode Retrieval (Full vs Event-Tag-Masked R@5)
    ax = axes[2]
    models_c = [
        "Econ.\nOnly",
        "Flat-\nSTMAE",
        "LGBM\n60s",
        "MOBA2Vec\nv3",
        "LGBM\n1 Hz",
    ]
    recs_c = [econ, flat, lgb60, moba, lgb1]
    full_r5 = [_f(_m(_m(r["b1_retrieval"])["full_stream"])["recall_at_5"]) for r in recs_c]
    mask_r5 = [_f(_m(_m(r["b1_retrieval"])["event_tag_masked"])["recall_at_5"]) for r in recs_c]
    x_c = np.arange(len(models_c))
    bf = ax.bar(
        x_c - w / 2,
        full_r5,
        width=w,
        color=C_MOBA,
        alpha=0.85,
        label="Full-Stream R@5",
        edgecolor="black",
        linewidth=0.5,
    )
    bm = ax.bar(
        x_c + w / 2,
        mask_r5,
        width=w,
        color=C_LGBM60,
        alpha=0.85,
        label="Event-Tag-Masked R@5",
        edgecolor="black",
        linewidth=0.5,
    )
    for bar, val in zip(bf, full_r5, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.012,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
        )
    for bar, val in zip(bm, mask_r5, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.012,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
        )
    ax.set_xticks(x_c)
    ax.set_xticklabels(models_c, fontsize=6.8)
    ax.set_ylabel("Recall@5 (higher is better)")
    ax.set_ylim(0.0, 0.99)
    ax.set_title("(c) B1 Retrieval Dual-Mode (127.8k Queries)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.8)

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.28)
    out_path = out_dir / "fig1_cross_patch_741.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig2_label_efficiency(results_root: Path, out_dir: Path) -> Path:
    """Figure 2: Benchmark 5a label efficiency curve (1%..100% of training series)."""
    moba_s2 = _load(results_root, "stage2/moba2vec_v3_s2_seed0/summary.json")
    flat_s2 = _load(results_root, "stage2/flat_stmae_s2_seed0/summary.json")
    lgb1 = _load(results_root, "stage1a/lgbm_1hz_seed0/summary.json")
    lgb60 = _load(results_root, "stage1a/lgbm_60s_seed0/summary.json")

    fracs = [1, 5, 10, 25, 100]
    fkeys = [f"frac_{f:03d}" for f in fracs]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.85))

    # (a) B4a WinProb NLL
    ax = axes[0]
    m_nll = [
        _f(_m(_m(_m(moba_s2["b5a_label_efficiency"])["b4a_winprob"])[k])["log_loss"]) for k in fkeys
    ]
    f_nll = [
        _f(_m(_m(_m(flat_s2["b5a_label_efficiency"])["b4a_winprob"])[k])["log_loss"]) for k in fkeys
    ]
    ax.plot(
        fracs, m_nll, marker="o", linewidth=2.2, color=C_MOBA, label="MOBA2Vec v3 (Frozen + Linear)"
    )
    ax.plot(
        fracs,
        f_nll,
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color=C_FLAT,
        label="FlatSTMAE (Frozen + Linear)",
    )
    ax.scatter(
        [10, 100],
        [
            _f(_m(_m(lgb1["b4a_winprob"])["frac_010"])["log_loss"]),
            _f(_m(_m(lgb1["b4a_winprob"])["frac_100"])["log_loss"]),
        ],
        color=C_LGBM1,
        marker="^",
        s=45,
        zorder=5,
        label="LightGBM 1 Hz (Supervised)",
    )
    ax.set_xscale("log")
    ax.set_xticks(fracs)
    ax.set_xticklabels([f"{f}%" for f in fracs])
    ax.set_xlabel("Labeled Training Series (%)")
    ax.set_ylabel("Log-Loss / NLL (lower is better)")
    ax.set_title("(a) B4a In-Match Win Probability")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # (b) B4b VAEP Obj AUPRC
    ax = axes[1]
    m_ap = [
        _f(_m(_m(_m(moba_s2["b5a_label_efficiency"])["b4b_vaep"])[k])["macro_objective_auprc"])
        for k in fkeys
    ]
    f_ap = [
        _f(_m(_m(_m(flat_s2["b5a_label_efficiency"])["b4b_vaep"])[k])["macro_objective_auprc"])
        for k in fkeys
    ]
    ax.plot(
        fracs, m_ap, marker="o", linewidth=2.2, color=C_MOBA, label="MOBA2Vec v3 (Frozen + Linear)"
    )
    ax.plot(
        fracs,
        f_ap,
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color=C_FLAT,
        label="FlatSTMAE (Frozen + Linear)",
    )
    ax.axhline(
        _f(_m(_m(lgb60["b4b_vaep"])["frac_100"])["macro_objective_auprc"]),
        color=C_LGBM60,
        linestyle=":",
        linewidth=1.5,
        label="LightGBM 1/60 Hz (100% Labels)",
    )
    ax.scatter(
        [10, 100],
        [
            _f(_m(_m(lgb1["b4b_vaep"])["frac_010"])["macro_objective_auprc"]),
            _f(_m(_m(lgb1["b4b_vaep"])["frac_100"])["macro_objective_auprc"]),
        ],
        color=C_LGBM1,
        marker="^",
        s=45,
        zorder=5,
        label="LightGBM 1 Hz (Supervised)",
    )
    ax.annotate(
        "10% MOBA2Vec ≈\n100% FlatSTMAE",
        xy=(10, m_ap[2]),
        xytext=(1.2, 0.455),
        arrowprops={"arrowstyle": "->", "color": C_MOBA, "lw": 1.1},
        fontsize=7.0,
        fontweight="bold",
        color=C_MOBA,
    )
    ax.set_xscale("log")
    ax.set_xticks(fracs)
    ax.set_xticklabels([f"{f}%" for f in fracs])
    ax.set_xlabel("Labeled Training Series (%)")
    ax.set_ylabel("Macro Objective AUPRC (higher is better)")
    ax.set_title("(b) B4b Short-Horizon VAEP (60 s)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.9)

    fig.tight_layout()
    out_path = out_dir / "fig2_label_efficiency.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig3_lobby_slot_audit(results_root: Path, out_dir: Path) -> Path:
    """Figure 3: B3 Lobby Slot-Order Leakage Audit via exact S_5 x S_5 hero permutation."""
    audit = _m(_load(results_root, "stage2_audits/b3_lobby_order_audit/summary.json")["results"])
    moba = _m(audit["moba2vec_v3"])
    flat = _m(audit["flat_stmae"])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))
    labels = ["FlatSTMAE\n(Fixed pid Order)", "MOBA2Vec v3\n(Exact S5 × S5)"]
    x = np.arange(len(labels))
    w = 0.34

    for idx, (metric_key, title, ylabel, ylim) in enumerate(
        [
            ("recall_at_5", "(a) B3b Confounder-Controlled R@5", "Recall@5", (0.0, 0.62)),
            ("mAP", "(b) B3b Confounder-Controlled mAP (95% CI)", "mAP", (0.0, 0.29)),
        ]
    ):
        ax = axes[idx]
        orig_vals = [
            _f(_m(_m(flat["original_pid_order"])["b3b_confounder_controlled"])[metric_key]),
            _f(_m(_m(moba["original_pid_order"])["b3b_confounder_controlled"])[metric_key]),
        ]
        perm_vals = [
            _f(_m(_m(flat["permuted_s5_x_s5"])["b3b_confounder_controlled"])[metric_key]),
            _f(_m(_m(moba["permuted_s5_x_s5"])["b3b_confounder_controlled"])[metric_key]),
        ]

        yerr_orig = None
        yerr_perm = None
        if metric_key == "mAP":
            o_cis = [
                _ci(_m(_m(flat["original_pid_order"])["b3b_confounder_controlled"])["mAP_ci95"]),
                _ci(_m(_m(moba["original_pid_order"])["b3b_confounder_controlled"])["mAP_ci95"]),
            ]
            p_cis = [
                _ci(_m(_m(flat["permuted_s5_x_s5"])["b3b_confounder_controlled"])["mAP_ci95"]),
                _ci(_m(_m(moba["permuted_s5_x_s5"])["b3b_confounder_controlled"])["mAP_ci95"]),
            ]
            yerr_orig = np.array(
                [
                    [v - lo for v, (lo, _) in zip(orig_vals, o_cis, strict=True)],
                    [hi - v for v, (_, hi) in zip(orig_vals, o_cis, strict=True)],
                ]
            )
            yerr_perm = np.array(
                [
                    [v - lo for v, (lo, _) in zip(perm_vals, p_cis, strict=True)],
                    [hi - v for v, (_, hi) in zip(perm_vals, p_cis, strict=True)],
                ]
            )

        b1 = ax.bar(
            x - w / 2,
            orig_vals,
            width=w,
            yerr=yerr_orig,
            capsize=3,
            color=[C_FLAT, C_MOBA],
            alpha=0.45,
            hatch="///",
            label="Original Lobby Order (pid 0..9)",
            edgecolor="black",
            linewidth=0.6,
        )
        b2 = ax.bar(
            x + w / 2,
            perm_vals,
            width=w,
            yerr=yerr_perm,
            capsize=3,
            color=[C_FLAT, C_MOBA],
            label="Random S5 × S5 Slot Permutation",
            edgecolor="black",
            linewidth=0.6,
        )

        for bar, val in zip(b1, orig_vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + (0.025 if metric_key == "mAP" else 0.015),
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )
        for bar, val in zip(b2, perm_vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + (0.015 if metric_key == "mAP" else 0.015),
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
            )

        drop_txt = "-33.5 pp!" if metric_key == "recall_at_5" else "-64%!"
        ax.annotate(
            drop_txt,
            xy=(0 + w / 2, perm_vals[0] + 0.045),
            xytext=(0.0, orig_vals[0] * 0.72),
            ha="center",
            fontsize=7.5,
            fontweight="bold",
            color="#B00020",
            arrowprops={"arrowstyle": "->", "color": "#B00020", "lw": 1.2},
        )
        ax.annotate(
            "0.000% drop\n(exact)",
            xy=(1 + w / 2, perm_vals[1] + 0.02),
            xytext=(1.02, perm_vals[1] + (0.08 if metric_key == "mAP" else 0.14)),
            ha="center",
            fontsize=7.0,
            fontweight="bold",
            color=C_MOBA,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        if idx == 0:
            ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.6)

    fig.tight_layout()
    out_path = out_dir / "fig3_lobby_slot_audit.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig4_ablations(results_root: Path, out_dir: Path) -> Path:
    """Figure 4: Complete 7-arm scientific ablation matrix on Patch 7.40 val."""
    seeds = [_load(results_root, f"stage15c/moba2vec_v3_seed{s}/summary.json") for s in (0, 1, 2)]
    abl_specs = [
        ("Full MOBA2Vec v3 (3-seed)", None, C_MOBA),
        (
            "No Net-Worth Channels",
            "stage2_ablations/ablation_no_networth_seed0/summary.json",
            "#56B4E9",
        ),
        (
            "No T_180 Augmentation",
            "stage2_ablations/ablation_no_tswap_seed0/summary.json",
            "#56B4E9",
        ),
        (
            "Modality: State + CL (no Map)",
            "stage2_ablations/ablation_st_cl_seed0/summary.json",
            C_LGBM1,
        ),
        ("Modality: State Only", "stage2_ablations/ablation_st_only_seed0/summary.json", C_LGBM1),
        ("SSL: ST-JEPA Only", "stage2_ablations/ablation_jepa_only_seed0/summary.json", C_V2),
        (
            "Hero-Aware FiLM (+50% Drop)",
            "stage2_ablations/ablation_hero_aware_seed0/summary.json",
            C_FLAT,
        ),
        (
            "Temporal Rate: 1/60 Hz",
            "stage2_ablations/ablation_rate_60s_seed0/summary.json",
            C_LGBM60,
        ),
    ]

    names = [s[0] for s in abl_specs]
    colors = [s[2] for s in abl_specs]

    def _extract_metric(rec: Mapping[str, object], kind: str) -> float:
        if kind == "b1m":
            return _f(_m(_m(rec["b1_retrieval"])["event_tag_masked"])["recall_at_5"])
        if kind == "b4b":
            return _f(_m(_m(rec["b4b_vaep"])["frac_100"])["macro_objective_auprc"])
        return _f(_m(_m(rec["b4c_teamfight"])["k_5s"])["auroc"])

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), sharey=True)
    y = np.arange(len(names))

    for ax, kind, title, xlim in [
        (axes[0], "b1m", "(a) B1 Masked R@5", (0.45, 0.76)),
        (axes[1], "b4b", "(b) B4b VAEP Obj AUPRC", (0.22, 0.50)),
        (axes[2], "b4c", "(c) B4c Teamfight (k=5s AUROC)", (0.64, 0.77)),
    ]:
        vals: list[float] = []
        errs: list[float] = []
        for _, path_rel, _ in abl_specs:
            if path_rel is None:
                s_vals = [_extract_metric(r, kind) for r in seeds]
                vals.append(float(np.mean(s_vals)))
                errs.append(float(np.std(s_vals, ddof=1)))
            else:
                vals.append(_extract_metric(_load(results_root, path_rel), kind))
                errs.append(0.0)
        bars = ax.barh(
            y,
            vals,
            color=colors,
            edgecolor="black",
            linewidth=0.5,
            height=0.65,
        )
        if errs[0] > 0.0:
            ax.errorbar(
                vals[0],
                y[0],
                xerr=errs[0],
                fmt="none",
                ecolor="black",
                elinewidth=1.0,
                capsize=2.5,
            )
        ax.axvline(vals[0], color=C_MOBA, linestyle="--", linewidth=0.9, alpha=0.65)
        for i, (bar, v) in enumerate(zip(bars, vals, strict=True)):
            pad = (errs[0] + 0.005) if i == 0 else 0.005
            ax.text(
                v + pad,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}",
                va="center",
                ha="left",
                fontsize=6.8,
            )
        ax.set_xlim(*xlim)
        ax.set_title(title)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=7.6)
    axes[0].invert_yaxis()

    fig.tight_layout()
    out_path = out_dir / "fig4_ablations.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig5_ssl_diagnostics(results_root: Path, out_dir: Path) -> Path:
    """Figure 5: SSL training diagnostics (v1 MVP vs v2 VICReg=1.0 failure vs v3 Hybrid)."""
    h_v1 = cast(
        list[Mapping[str, object]],
        _load(results_root, "stage15/moba2vec_mvp_seed0/history.json")["epochs"],
    )
    h_v2 = cast(
        list[Mapping[str, object]],
        _load(results_root, "stage15b/moba2vec_v2_seed0/history.json")["epochs"],
    )
    h_v3 = cast(
        list[Mapping[str, object]],
        _load(results_root, "stage15c/moba2vec_v3_seed0/history.json")["epochs"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))

    for lbl, hist, col, ls in [
        ("v1 MVP (λ_vc=0.10, no L_recon)", h_v1, C_V1, "--"),
        ("v2 Diagnostic (λ_vc=1.00 — noise)", h_v2, C_V2, ":"),
        ("v3 Final (λ_vc=0.05 + L_recon + MacroDrop)", h_v3, C_MOBA, "-"),
    ]:
        ep = [_f(r["epoch"]) for r in hist]
        jepa = [_f(r["train_jepa"]) for r in hist]
        rk = [_f(r["val_rankme"]) for r in hist]
        axes[0].plot(ep, jepa, color=col, linestyle=ls, linewidth=1.9, label=lbl)
        axes[1].plot(ep, rk, color=col, linestyle=ls, linewidth=1.9, label=lbl)

    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("ST-JEPA Latent Loss (log scale)")
    axes[0].set_title("(a) ST-JEPA Predictive Convergence")
    axes[0].annotate(
        "v2 JEPA degrades 3.6×\n(VICReg noise)",
        xy=(32, 0.065),
        xytext=(15, 0.20),
        arrowprops={"arrowstyle": "->", "color": C_V2, "lw": 1.0},
        fontsize=6.9,
        fontweight="bold",
        color=C_V2,
    )
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.5)

    axes[1].axhline(
        40.0, color=C_ECON, linestyle="--", linewidth=1.0, label="Stage 1.5 Collapse Gate (40)"
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation RankMe (of 384 dims)")
    axes[1].set_title("(b) Effective Dimensionality (RankMe)")
    axes[1].set_ylim(20.0, 395.0)
    axes[1].legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

    fig.tight_layout()
    out_path = out_dir / "fig5_ssl_diagnostics.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _draw_minimap_panel(
    ax: Axes,
    panel_data: Mapping[str, object],
    *,
    title: str,
    show_legend: bool = False,
) -> None:
    """Render a stylized 2D Dota 2 minimap with 1 Hz trajectories, entities, and combat arcs."""
    ax.set_facecolor("#F6F8F5")
    # Diagonal river band (x + y = 0)
    rx = np.linspace(-1.05, 1.05, 50)
    ax.fill_between(rx, -rx - 0.10, -rx + 0.10, color="#DCEEF8", alpha=0.7, zorder=0)
    ax.plot([-1.05, 1.05], [1.05, -1.05], color="#9CCAE8", linewidth=0.7, linestyle=":", zorder=1)
    # Radiant & Dire base corners
    ax.scatter([-0.82], [-0.82], s=55, marker="s", color=C_MOBA, alpha=0.25, zorder=1)
    ax.scatter([0.82], [0.82], s=55, marker="s", color=C_FLAT, alpha=0.25, zorder=1)

    # Map entities (buildings, Roshan, wards)
    entities = cast(list[Mapping[str, object]], panel_data.get("map_entities", []))
    for ent in entities:
        ex, ey = _f(ent.get("x")), _f(ent.get("y"))
        side = _f(ent.get("side"))
        col = C_MOBA if side < -0.5 else (C_FLAT if side > 0.5 else "#6A3D9A")
        if _f(ent.get("is_roshan")) > 0.5:
            ax.scatter(
                [ex], [ey], s=42, marker="*", color="#6A3D9A", edgecolor="black", lw=0.4, zorder=3
            )
        elif _f(ent.get("is_ward")) > 0.5:
            ax.scatter([ex], [ey], s=14, marker="^", color=col, alpha=0.7, zorder=2)
        elif _f(ent.get("is_building")) > 0.5:
            ax.scatter([ex], [ey], s=12, marker="s", color=col, alpha=0.35, zorder=2)

    pos_x = np.asarray(panel_data.get("pos_x", []), dtype=np.float64)  # (T, 10)
    pos_y = np.asarray(panel_data.get("pos_y", []), dtype=np.float64)
    if pos_x.ndim == 2 and pos_x.shape[0] >= 2:
        t_len = pos_x.shape[0]
        k0_idx = min(t_len - 1, max(0, t_len - 6))
        for h in range(10):
            col = C_MOBA if h < 5 else C_FLAT
            lbl = None
            if show_legend and h == 0:
                lbl = "Radiant (5)"
            elif show_legend and h == 5:
                lbl = "Dire (5)"
            ax.plot(pos_x[:, h], pos_y[:, h], color=col, linewidth=1.1, alpha=0.75, zorder=4)
            ax.scatter(
                [pos_x[k0_idx, h]],
                [pos_y[k0_idx, h]],
                s=22,
                color=col,
                edgecolor="white",
                linewidth=0.5,
                zorder=5,
                label=lbl,
            )
            # Arrowhead at end of trajectory
            ax.annotate(
                "",
                xy=(pos_x[-1, h], pos_y[-1, h]),
                xytext=(pos_x[-2, h], pos_y[-2, h]),
                arrowprops={
                    "arrowstyle": "->",
                    "color": col,
                    "lw": 0.9,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
                zorder=5,
            )

        # Combat arcs (damage + CC in [0, +5s])
        arcs = cast(list[Mapping[str, object]], panel_data.get("combat_arcs", []))
        for arc in arcs[:12]:
            src = int(_f(arc.get("src")))
            dst = int(_f(arc.get("dst")))
            if 0 <= src < 10 and 0 <= dst < 10:
                ax.plot(
                    [pos_x[k0_idx, src], pos_x[k0_idx, dst]],
                    [pos_y[k0_idx, src], pos_y[k0_idx, dst]],
                    color=C_LGBM60,
                    linewidth=0.85,
                    alpha=0.65,
                    linestyle="-",
                    zorder=3,
                )

    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([-1.0, 0.0, 1.0])
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.set_xticklabels(["-1", "0", "+1"], fontsize=6.5)
    ax.set_yticklabels(["-1", "0", "+1"], fontsize=6.5)
    ax.set_title(title, fontsize=8.0)
    if show_legend:
        ax.legend(loc="upper left", frameon=True, framealpha=0.88, fontsize=6.2, handletextpad=0.3)


def make_fig6_qualitative_case(results_root: Path, out_dir: Path) -> Path | None:
    """Figure 6: Real Patch 7.41 even-gold teamfight case study + cross-patch masked retrieval."""
    case_path = results_root / "stage3_trilha_a" / "diagnostics" / "qualitative_case_study.json"
    if not case_path.exists():
        return None
    data = read_json(case_path)
    q = _m(data["query"])
    curves = _m(data["causal_curves"])
    neighbors = cast(list[Mapping[str, object]], data["retrieved_event_tag_masked"])

    fig, axes = plt.subplots(
        1, 4, figsize=(11.2, 2.75), gridspec_kw={"width_ratios": [1.0, 1.35, 1.0, 1.0]}
    )

    # (a) Query teamfight minimap
    dnw = _f(q.get("diff_net_worth_gold_at_k0"))
    gmin = _f(q.get("game_min"))
    winner = "Radiant" if _f(q.get("radiant_won_fight")) > 0.5 else "Dire"
    _draw_minimap_panel(
        axes[0],
        q,
        title=f"(a) Query 7.41 ({gmin:.1f}m, ΔNW={dnw:+.0f}g)\nWinner: {winner}",
        show_legend=True,
    )

    # (b) Live causal curves (-30s to +25s)
    ax = axes[1]
    ts = np.asarray(curves["rel_seconds"], dtype=np.float64)
    pm = np.asarray(curves["moba2vec_prob"], dtype=np.float64)
    pl = np.asarray(curves["lgbm_1hz_prob"], dtype=np.float64)
    pe = np.asarray(curves["economy_only_prob"], dtype=np.float64)
    # Show probability of the actual fight winner so upward = more accurate
    if _f(q.get("radiant_won_fight")) < 0.5:
        pm, pl, pe = 1.0 - pm, 1.0 - pl, 1.0 - pe
    ax.plot(ts, pm, color=C_MOBA, linewidth=2.1, label="MOBA2Vec v3 (Frozen)")
    ax.plot(ts, pl, color=C_LGBM1, linewidth=1.6, linestyle="--", label="LightGBM 1 Hz (Sup.)")
    ax.plot(ts, pe, color=C_ECON, linewidth=1.3, linestyle=":", label="Economy-Only")
    ax.axhline(0.5, color="black", linewidth=0.6, alpha=0.35)
    ax.axvline(0.0, color=C_FLAT, linewidth=1.0, linestyle="-.", alpha=0.8)
    ax.axvline(5.0, color=C_V2, linewidth=0.9, linestyle=":", alpha=0.8)
    ax.text(-1.2, 0.30, "k=0s", color=C_FLAT, fontsize=6.6, fontweight="bold", ha="right")
    ax.text(6.0, 0.30, "k=5s", color=C_V2, fontsize=6.6, fontweight="bold", ha="left")
    ax.set_xlim(-30, 25)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Time Relative to Fight Onset (s)")
    ax.set_ylabel("P(Actual Fight Winner)")
    ax.set_title("(b) Live Causal Teamfight Forecast (1 Hz)", fontsize=8.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.2)

    # (c) & (d) Retrieved neighbors under Event-Tag-Masked mode
    for idx, panel_lbl in enumerate(("(c) Masked Retr.", "(d) Cross-Patch Retr.")):
        if idx < len(neighbors):
            nb = neighbors[idx]
            sim = _f(nb.get("cosine_sim"))
            patch = str(nb.get("patch", ""))
            shared = int(_f(nb.get("shared_heroes")))
            _draw_minimap_panel(
                axes[2 + idx],
                nb,
                title=f"{panel_lbl} (Patch {patch})\ncos={sim:.2f}, shared heroes={shared}/10",
                show_legend=False,
            )

    fig.tight_layout()
    out_path = out_dir / "fig6_qualitative_case.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate all publication-grade paper PDF figures."
    )
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()

    _configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = [
        make_fig1_cross_patch(args.results_root, args.out_dir),
        make_fig2_label_efficiency(args.results_root, args.out_dir),
        make_fig3_lobby_slot_audit(args.results_root, args.out_dir),
        make_fig4_ablations(args.results_root, args.out_dir),
        make_fig5_ssl_diagnostics(args.results_root, args.out_dir),
    ]
    p6 = make_fig6_qualitative_case(args.results_root, args.out_dir)
    if p6 is not None:
        paths.append(p6)
    for p in paths:
        print(f"Generated figure -> {p}")


if __name__ == "__main__":
    main()

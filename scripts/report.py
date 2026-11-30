#!/usr/bin/env python3
"""Aggregate results/<stage>/<run>/summary.json into Markdown and LaTeX paper tables."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np

from moba2vec.config import read_json


def _fmt(val: object, digits: int = 3) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if f != f:  # NaN
            return "--"
        return f"{f:.{digits}f}"
    return "--"


def _as_map(obj: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], obj) if isinstance(obj, Mapping) else {}


def _escape_tex(text: str) -> str:
    return text.replace("_", "\\_")


def _render_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def _render_latex_table(
    headers: list[str], rows: list[list[str]], *, caption: str, label: str
) -> str:
    col_spec = "l" + "r" * (len(headers) - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(_escape_tex(h) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(_escape_tex(c) for c in row) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"\\caption{{{_escape_tex(caption)}}}",
            f"\\label{{{label}}}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _iter_model_records(results_root: Path) -> list[tuple[str, Mapping[str, object]]]:
    """Flatten summaries (expanding confounders into individual rows)."""
    records: list[tuple[str, Mapping[str, object]]] = []
    if not results_root.exists():
        return records

    for summary_path in sorted(results_root.rglob("summary.json")):
        data = read_json(summary_path)
        run_label = f"{summary_path.parent.parent.name}/{summary_path.parent.name}"
        if "confounders" in data and isinstance(data["confounders"], Mapping):
            conf_map = cast(Mapping[str, object], data["confounders"])
            for kind, sub in sorted(conf_map.items()):
                if isinstance(sub, Mapping):
                    records.append((f"{run_label}:{kind}", cast(Mapping[str, object], sub)))
        elif "b1_retrieval" in data or "b4a_winprob" in data:
            records.append((run_label, data))
    return records


def generate_tables(results_root: Path, out_dir: Path) -> dict[str, Path]:
    """Generate stage1_b1 and stage1_b4 Markdown + LaTeX tables from results/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _iter_model_records(results_root)

    # Table 1: Benchmark 1 Dual-Mode (Full-Stream AND Event-Tag-Masked side by side)
    b1_headers = [
        "Run",
        "Full mAP",
        "Full R@5",
        "Full NDCG@10",
        "Masked mAP",
        "Masked R@5",
        "Masked NDCG@10",
    ]
    b1_rows: list[list[str]] = []
    for name, rec in records:
        b1 = _as_map(rec.get("b1_retrieval"))
        if not b1:
            continue
        fs = _as_map(b1.get("full_stream"))
        mk = _as_map(b1.get("event_tag_masked"))
        b1_rows.append(
            [
                name,
                _fmt(fs.get("mAP")),
                _fmt(fs.get("recall_at_5")),
                _fmt(fs.get("ndcg_at_10")),
                _fmt(mk.get("mAP")),
                _fmt(mk.get("recall_at_5")),
                _fmt(mk.get("ndcg_at_10")),
            ]
        )

    # Table 2: Benchmark 4a/b/c (Causal Predictive Probes)
    b4_headers = [
        "Run",
        "B4a NLL (100%)",
        "B4a Brier (100%)",
        "B4a AUROC (10%)",
        "B4b Obj AUPRC",
        "B4b dNW RMSE",
        "B4c k=0s AUROC",
        "B4c k=5s AUROC",
    ]
    b4_rows: list[list[str]] = []
    for name, rec in records:
        b4a = _as_map(rec.get("b4a_winprob"))
        b4b = _as_map(rec.get("b4b_vaep"))
        b4c = _as_map(rec.get("b4c_teamfight"))
        if not (b4a or b4b or b4c):
            continue
        b4a_100 = _as_map(b4a.get("frac_100"))
        b4a_010 = _as_map(b4a.get("frac_010"))
        b4b_100 = _as_map(b4b.get("frac_100"))
        b4c_k0 = _as_map(b4c.get("k_0s"))
        b4c_k5 = _as_map(b4c.get("k_5s"))
        b4_rows.append(
            [
                name,
                _fmt(b4a_100.get("log_loss")),
                _fmt(b4a_100.get("brier")),
                _fmt(b4a_010.get("auroc")),
                _fmt(b4b_100.get("macro_objective_auprc")),
                _fmt(b4b_100.get("delta_nw_rmse")),
                _fmt(b4c_k0.get("auroc")),
                _fmt(b4c_k5.get("auroc")),
            ]
        )

    written: dict[str, Path] = {}
    b1_md = out_dir / "stage1_b1.md"
    b1_tex = out_dir / "stage1_b1.tex"
    b1_md.write_text(_render_markdown_table(b1_headers, b1_rows), encoding="utf-8")
    b1_tex.write_text(
        _render_latex_table(
            b1_headers,
            b1_rows,
            caption="Benchmark 1 Tactical Retrieval (Dual-Mode: Full-Stream vs Event-Tag-Masked).",
            label="tab:stage1_b1",
        ),
        encoding="utf-8",
    )
    written["stage1_b1_md"] = b1_md
    written["stage1_b1_tex"] = b1_tex

    b4_md = out_dir / "stage1_b4.md"
    b4_tex = out_dir / "stage1_b4.tex"
    b4_md.write_text(_render_markdown_table(b4_headers, b4_rows), encoding="utf-8")
    b4_tex.write_text(
        _render_latex_table(
            b4_headers,
            b4_rows,
            caption="Benchmark 4 Causal Predictive Probes (B4a WinProb, B4b VAEP, B4c Teamfight).",
            label="tab:stage1_b4",
        ),
        encoding="utf-8",
    )
    written["stage1_b4_md"] = b4_md
    written["stage1_b4_tex"] = b4_tex

    # Table 3: Stage 2 Benchmark 2 (Noise Robustness R@5 across perturbations at severity 1/2/3)
    s2_records: list[tuple[str, Mapping[str, object]]] = []
    if results_root.exists():
        for sp in sorted(results_root.rglob("summary.json")):
            data = read_json(sp)
            if "b2_noise_robustness" in data or "b3_match_encoder" in data:
                lbl = f"{sp.parent.parent.name}/{sp.parent.name}"
                s2_records.append((lbl, data))

    if s2_records:
        b2_headers = [
            "Run",
            "Drop S1/S3 R@5",
            "Jitter S1/S3 R@5",
            "Shift S1/S3 R@5",
            "ModDrop S1/S3 R@5",
        ]
        b2_rows: list[list[str]] = []
        for name, rec in s2_records:
            b2 = _as_map(rec.get("b2_noise_robustness"))
            if not b2:
                continue

            def _pair(kind: str, b2_map: Mapping[str, object] = b2) -> str:
                km = _as_map(b2_map.get(kind))
                s1 = _fmt(_as_map(km.get("sev_1")).get("recall_at_5"))
                s3 = _fmt(_as_map(km.get("sev_3")).get("recall_at_5"))
                return f"{s1} / {s3}"

            b2_rows.append(
                [
                    name,
                    _pair("temporal_drop"),
                    _pair("spatial_jitter"),
                    _pair("temporal_shift"),
                    _pair("modality_dropout"),
                ]
            )
        b2_md = out_dir / "stage2_b2.md"
        b2_tex = out_dir / "stage2_b2.tex"
        b2_md.write_text(_render_markdown_table(b2_headers, b2_rows), encoding="utf-8")
        b2_tex.write_text(
            _render_latex_table(
                b2_headers,
                b2_rows,
                caption="Benchmark 2 Play2vec-style Noise Robustness (R@5 at Severity 1 / 3).",
                label="tab:stage2_b2",
            ),
            encoding="utf-8",
        )
        written["stage2_b2_md"] = b2_md
        written["stage2_b2_tex"] = b2_tex

        # Table 4: Stage 2 Benchmark 3 (Team Style Fingerprinting + Linear CKA)
        b3_headers = [
            "Run",
            "B3a mAP",
            "B3a R@5",
            "B3b mAP",
            "B3b R@5",
            "CKA Draft",
            "CKA Econ",
        ]
        b3_rows: list[list[str]] = []
        for name, rec in s2_records:
            for key, suffix in (("b3_match_encoder", "L2-Match"), ("b3_mean_pool", "MeanPool")):
                b3 = _as_map(rec.get(key))
                if not b3:
                    continue
                b3a = _as_map(b3.get("b3a_cross_series"))
                b3b = _as_map(b3.get("b3b_confounder_controlled"))
                b3_rows.append(
                    [
                        f"{name} ({suffix})",
                        _fmt(b3a.get("mAP")),
                        _fmt(b3a.get("recall_at_5")),
                        _fmt(b3b.get("mAP")),
                        _fmt(b3b.get("recall_at_5")),
                        _fmt(b3.get("linear_cka_vs_draft")),
                        _fmt(b3.get("linear_cka_vs_economy")),
                    ]
                )
        b3_md = out_dir / "stage2_b3.md"
        b3_tex = out_dir / "stage2_b3.tex"
        b3_md.write_text(_render_markdown_table(b3_headers, b3_rows), encoding="utf-8")
        b3_tex.write_text(
            _render_latex_table(
                b3_headers,
                b3_rows,
                caption="Benchmark 3 Team Style Fingerprinting (B3a/B3b) and Confounder CKA.",
                label="tab:stage2_b3",
            ),
            encoding="utf-8",
        )
        written["stage2_b3_md"] = b3_md
        written["stage2_b3_tex"] = b3_tex

        # Table 5: Stage 2 Benchmark 5a (Label Efficiency 1%..100%)
        b5_headers = [
            "Run",
            "B4a NLL 1%",
            "5%",
            "10%",
            "25%",
            "100%",
            "B4b AUPRC 1%",
            "10%",
            "100%",
        ]
        b5_rows: list[list[str]] = []
        for name, rec in s2_records:
            b5 = _as_map(rec.get("b5a_label_efficiency"))
            b5a = _as_map(b5.get("b4a_winprob"))
            b5b = _as_map(b5.get("b4b_vaep"))
            if not (b5a or b5b):
                continue
            b5_rows.append(
                [
                    name,
                    _fmt(_as_map(b5a.get("frac_001")).get("log_loss")),
                    _fmt(_as_map(b5a.get("frac_005")).get("log_loss")),
                    _fmt(_as_map(b5a.get("frac_010")).get("log_loss")),
                    _fmt(_as_map(b5a.get("frac_025")).get("log_loss")),
                    _fmt(_as_map(b5a.get("frac_100")).get("log_loss")),
                    _fmt(_as_map(b5b.get("frac_001")).get("macro_objective_auprc")),
                    _fmt(_as_map(b5b.get("frac_010")).get("macro_objective_auprc")),
                    _fmt(_as_map(b5b.get("frac_100")).get("macro_objective_auprc")),
                ]
            )
        b5_md = out_dir / "stage2_b5a.md"
        b5_tex = out_dir / "stage2_b5a.tex"
        b5_md.write_text(_render_markdown_table(b5_headers, b5_rows), encoding="utf-8")
        b5_tex.write_text(
            _render_latex_table(
                b5_headers,
                b5_rows,
                caption="Benchmark 5a Label Efficiency Curve across 1% to 100% Training Series.",
                label="tab:stage2_b5a",
            ),
            encoding="utf-8",
        )
        written["stage2_b5a_md"] = b5_md
        written["stage2_b5a_tex"] = b5_tex

    written.update(generate_paper_latex_tables(results_root, out_dir))
    return written


def _fval(obj: object) -> float:
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return float(obj)
    return float("nan")


def _fmt_cell(
    val: float, best_all: float, best_neural: float, is_neural: bool, digits: int = 3
) -> str:
    if val != val:
        return "--"
    txt = f"{val:.{digits}f}"
    if txt.startswith("0."):
        txt = txt[1:]
    is_best_all = abs(round(val, digits) - round(best_all, digits)) < 1e-9
    is_best_neu = is_neural and abs(round(val, digits) - round(best_neural, digits)) < 1e-9
    if is_best_all and is_best_neu:
        return f"\\underline{{\\textbf{{{txt}}}}}"
    if is_best_all:
        return f"\\textbf{{{txt}}}"
    if is_best_neu:
        return f"\\underline{{{txt}}}"
    return txt


def generate_paper_latex_tables(results_root: Path, out_dir: Path) -> dict[str, Path]:
    """Auto-generate publication-ready LaTeX tabular bodies directly from verified JSONs."""
    written: dict[str, Path] = {}

    # 1. Stage 4 Locked Patch 7.41 Main Table (zero manual transcription)
    s4 = results_root / "stage4_patch741"
    if (s4 / "moba2vec_v3_patch741_seed0" / "summary.json").exists():
        conf = _as_map(
            read_json(s4 / "confounders_patch741_seed0" / "summary.json").get("confounders")
        )
        lgb60 = read_json(s4 / "lgbm_60s_patch741_seed0" / "summary.json")
        lgb1 = read_json(s4 / "lgbm_1hz_patch741_seed0" / "summary.json")
        flat = read_json(s4 / "flat_stmae_patch741_seed0" / "summary.json")
        moba = read_json(s4 / "moba2vec_v3_patch741_seed0" / "summary.json")

        rows_spec: list[tuple[str, Mapping[str, object], bool, bool]] = [
            ("Draft-Only (Conf.)", _as_map(conf.get("draft_only")), False, False),
            ("Duration+Score (Conf.)", _as_map(conf.get("duration_score")), False, False),
            ("Economy-Only (Conf.)", _as_map(conf.get("economy_only")), False, True),
            ("Tabular 1/60\\,Hz (PCA/LGBM)", lgb60, False, False),
            ("Tabular 1\\,Hz (PCA/LGBM)", lgb1, False, True),
            ("\\flatmae{} (19.90M, Frozen)", flat, True, False),
            ("\\textbf{\\moba{} (12.95M, Frozen)}", moba, True, False),
        ]

        # Metric extractors: (getter, higher_is_better)
        def _cols(r: Mapping[str, object]) -> list[float]:
            b1f = _as_map(_as_map(r.get("b1_retrieval")).get("full_stream"))
            b1m = _as_map(_as_map(r.get("b1_retrieval")).get("event_tag_masked"))
            a100 = _as_map(_as_map(r.get("b4a_winprob")).get("frac_100"))
            a010 = _as_map(_as_map(r.get("b4a_winprob")).get("frac_010"))
            b100 = _as_map(_as_map(r.get("b4b_vaep")).get("frac_100"))
            c = _as_map(r.get("b4c_teamfight"))
            return [
                _fval(b1f.get("recall_at_5")),
                _fval(b1m.get("recall_at_5")),
                _fval(b1m.get("mAP")),
                _fval(a100.get("log_loss")),
                _fval(a100.get("brier")),
                _fval(a100.get("auroc")),
                _fval(a010.get("log_loss")),
                _fval(a010.get("auroc")),
                _fval(a010.get("ece")),
                _fval(b100.get("macro_objective_auprc")),
                _fval(b100.get("delta_nw_rmse")),
                _fval(_as_map(c.get("k_0s")).get("auroc")),
                _fval(_as_map(c.get("k_3s")).get("auroc")),
                _fval(_as_map(c.get("k_5s")).get("auroc")),
            ]

        higher = [
            True,
            True,
            True,
            False,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            True,
            True,
        ]
        mat = [_cols(r) for _, r, _, _ in rows_spec]
        best_all: list[float] = []
        best_neu: list[float] = []
        for ci, hi in enumerate(higher):
            all_v = [row[ci] for row in mat if row[ci] == row[ci]]
            neu_v = [
                mat[ri][ci]
                for ri, (_, _, is_n, _) in enumerate(rows_spec)
                if is_n and mat[ri][ci] == mat[ri][ci]
            ]
            best_all.append(max(all_v) if hi else min(all_v))
            best_neu.append(max(neu_v) if hi else min(neu_v))

        lines = [
            "\\begin{tabular}{@{}l c cc ccc ccc cc ccc@{}}",
            "\\toprule",
            (
                "& \\textbf{B1F} & \\multicolumn{2}{c}{\\textbf{B1 Masked}} "
                "& \\multicolumn{3}{c}{\\textbf{B4a (100\\%)}} "
                "& \\multicolumn{3}{c}{\\textbf{B4a (10\\%)}} "
                "& \\multicolumn{2}{c}{\\textbf{B4b (100\\%)}} "
                "& \\multicolumn{3}{c}{\\textbf{B4c Fight AUC}} \\\\"
            ),
            (
                "\\cmidrule(lr){2-2}\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}"
                "\\cmidrule(lr){8-10}\\cmidrule(lr){11-12}\\cmidrule(lr){13-15}"
            ),
            (
                "\\textbf{Model (7.40$\\to$7.41)} & R@5$\\uparrow$ & R@5$\\uparrow$ "
                "& mAP$\\uparrow$ & NLL$\\downarrow$ & Brier$\\downarrow$ & AUC$\\uparrow$ "
                "& NLL$\\downarrow$ & AUC$\\uparrow$ & ECE$\\downarrow$ & AP$\\uparrow$ "
                "& RMSE$\\downarrow$ & $0\\,\\mathrm{s}$ & $3\\,\\mathrm{s}$ "
                "& $5\\,\\mathrm{s}$ \\\\"
            ),
            "\\midrule",
        ]
        for ri, (lbl, _, is_n, add_mid) in enumerate(rows_spec):
            cells = [
                _fmt_cell(mat[ri][ci], best_all[ci], best_neu[ci], is_n)
                for ci in range(len(higher))
            ]
            lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
            if add_mid:
                lines.append("\\midrule")
        lines.extend(["\\bottomrule", "\\end{tabular}"])
        p = out_dir / "paper_stage4.tex"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written["paper_stage4_tex"] = p

        # 2. B4b Sub-Objective Decomposition Table (Multikills vs Structural Objectives)
        m_100 = _as_map(_as_map(_as_map(moba.get("b4b_vaep")).get("frac_100")).get("per_objective"))
        l_100 = _as_map(_as_map(_as_map(lgb1.get("b4b_vaep")).get("frac_100")).get("per_objective"))
        f_100 = _as_map(_as_map(_as_map(flat.get("b4b_vaep")).get("frac_100")).get("per_objective"))
        m_010 = _as_map(_as_map(_as_map(moba.get("b4b_vaep")).get("frac_010")).get("per_objective"))
        l_010 = _as_map(_as_map(_as_map(lgb1.get("b4b_vaep")).get("frac_010")).get("per_objective"))
        groups = [
            ("Multikill (Rad/Dir)", ("radiant_multikill", "dire_multikill")),
            ("Roshan (Rad/Dir)", ("radiant_roshan", "dire_roshan")),
            ("Barracks (Rad/Dir)", ("radiant_rax_gain", "dire_rax_gain")),
            ("Tower (Rad/Dir)", ("radiant_tower_gain", "dire_tower_gain")),
        ]
        sub_lines = [
            "\\begin{tabular}{@{}l ccc cc@{}}",
            "\\toprule",
            (
                "& \\multicolumn{3}{c}{\\textbf{100\\% Labels (AUPRC$\\uparrow$)}} "
                "& \\multicolumn{2}{c}{\\textbf{10\\% Labels (AUPRC$\\uparrow$)}} \\\\"
            ),
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
            (
                "\\textbf{B4b Objective Group} & \\flatmae{} & LGBM 1\\,Hz "
                "& \\moba{} & LGBM 1\\,Hz & \\moba{} \\\\"
            ),
            "\\midrule",
        ]
        for glbl, keys in groups:
            f100 = float(np.mean([_fval(_as_map(f_100.get(k)).get("auprc")) for k in keys]))
            l100 = float(np.mean([_fval(_as_map(l_100.get(k)).get("auprc")) for k in keys]))
            m100 = float(np.mean([_fval(_as_map(m_100.get(k)).get("auprc")) for k in keys]))
            l010 = float(np.mean([_fval(_as_map(l_010.get(k)).get("auprc")) for k in keys]))
            m010 = float(np.mean([_fval(_as_map(m_010.get(k)).get("auprc")) for k in keys]))
            b100 = max(f100, l100, m100)
            b010 = max(l010, m010)
            c_f100 = _fmt_cell(f100, b100, -1, False)
            c_l100 = _fmt_cell(l100, b100, -1, False)
            c_m100 = _fmt_cell(m100, b100, -1, False)
            c_l010 = _fmt_cell(l010, b010, -1, False)
            c_m010 = _fmt_cell(m010, b010, -1, False)
            sub_lines.append(f"{glbl} & {c_f100} & {c_l100} & {c_m100} & {c_l010} & {c_m010} \\\\")
        sub_lines.extend(["\\bottomrule", "\\end{tabular}"])
        p_sub = out_dir / "paper_b4b_subobj.tex"
        p_sub.write_text("\n".join(sub_lines) + "\n", encoding="utf-8")
        written["paper_b4b_subobj_tex"] = p_sub

    # 3. Stage 1.5 Evolution + 3-Seed Stability (with exact 3-seed RankMe mean ± std)
    if (results_root / "stage15c" / "moba2vec_v3_seed2" / "summary.json").exists():
        v1 = read_json(results_root / "stage15" / "moba2vec_mvp_seed0" / "summary.json")
        v2 = read_json(results_root / "stage15b" / "moba2vec_v2_seed0" / "summary.json")
        v3s = [
            read_json(results_root / "stage15c" / f"moba2vec_v3_seed{i}" / "summary.json")
            for i in (0, 1, 2)
        ]

        def _last_rk(rel: str) -> float:
            h = read_json(results_root / rel)
            eps = cast(list[Mapping[str, object]], h.get("epochs", []))
            return _fval(eps[-1].get("val_rankme")) if eps else float("nan")

        rk_v1 = _last_rk("stage15/moba2vec_mvp_seed0/history.json")
        rk_v2 = _last_rk("stage15b/moba2vec_v2_seed0/history.json")
        rk_v3s = [_last_rk(f"stage15c/moba2vec_v3_seed{i}/history.json") for i in (0, 1, 2)]

        def _dev_cols(r: Mapping[str, object]) -> list[float]:
            return [
                _fval(
                    _as_map(_as_map(r.get("b1_retrieval")).get("event_tag_masked")).get(
                        "recall_at_5"
                    )
                ),
                _fval(_as_map(_as_map(r.get("b4a_winprob")).get("frac_100")).get("log_loss")),
                _fval(_as_map(_as_map(r.get("b4a_winprob")).get("frac_010")).get("log_loss")),
                _fval(
                    _as_map(_as_map(r.get("b4b_vaep")).get("frac_100")).get("macro_objective_auprc")
                ),
                _fval(_as_map(_as_map(r.get("b4c_teamfight")).get("k_5s")).get("auroc")),
            ]

        c_v1 = _dev_cols(v1)
        c_v2 = _dev_cols(v2)
        c_v3s = [_dev_cols(r) for r in v3s]
        c_mean = [float(np.mean([row[i] for row in c_v3s])) for i in range(5)]
        c_std = [float(np.std([row[i] for row in c_v3s], ddof=1)) for i in range(5)]

        def _s3(x: float) -> str:
            t = f"{x:.3f}"
            return t[1:] if t.startswith("0.") else t

        dev_lines = [
            "\\begin{tabular}{@{}l c c c c c c@{}}",
            "\\toprule",
            (
                "\\textbf{Variant (Patch 7.40 \\texttt{val})} & RankMe & B1M R@5$\\uparrow$ "
                "& B4a NLL$\\downarrow$ & B4a$_{10\\%}$ NLL$\\downarrow$ "
                "& B4b AP$\\uparrow$ & B4c$_{5\\mathrm{s}}$$\\uparrow$ \\\\"
            ),
            "\\midrule",
            f"Base ($\\lambda_{{\\mathrm{{vc}}}}{{=}}0.10$) & {rk_v1:.1f} & "
            + " & ".join(_s3(x) for x in c_v1)
            + " \\\\",
            f"High-VICReg ($\\lambda_{{\\mathrm{{vc}}}}{{=}}1.00$) & {rk_v2:.1f} & "
            + " & ".join(_s3(x) for x in c_v2)
            + " \\\\",
            "\\midrule",
            f"\\moba{{}} (seed 0) & {rk_v3s[0]:.1f} & "
            + " & ".join(_s3(x) for x in c_v3s[0])
            + " \\\\",
            f"\\textbf{{\\moba{{}} 3-Seed Mean}} & {float(np.mean(rk_v3s)):.1f} & "
            + " & ".join(_s3(x) for x in c_mean)
            + " \\\\",
            f"\\ \\ $\\pm$ Std (seeds 0,1,2) & $\\pm${float(np.std(rk_v3s, ddof=1)):.1f} & "
            + " & ".join(f"$\\pm${_s3(x)}" if x >= 0.0005 else "$<$.001" for x in c_std)
            + " \\\\",
            "\\bottomrule",
            "\\end{tabular}",
        ]
        p_dev = out_dir / "paper_dev_seeds.tex"
        p_dev.write_text("\n".join(dev_lines) + "\n", encoding="utf-8")
        written["paper_dev_seeds_tex"] = p_dev

    # 4. Controlled 7-Arm Ablations Table (explicit B4a 10% AUC header, exact bolds)
    abl_dir = results_root / "stage2_ablations"
    if (abl_dir / "ablation_rate_60s_seed0" / "summary.json").exists():
        abl_specs = [
            (
                "\\textbf{Full \\moba{}}",
                results_root / "stage15c" / "moba2vec_v3_seed0" / "summary.json",
                True,
            ),
            (
                "No Net-Worth Channels",
                abl_dir / "ablation_no_networth_seed0" / "summary.json",
                False,
            ),
            (
                "No $\\tswap$ Augmentation",
                abl_dir / "ablation_no_tswap_seed0" / "summary.json",
                False,
            ),
            (
                "State + CombatLog (no Map)",
                abl_dir / "ablation_st_cl_seed0" / "summary.json",
                False,
            ),
            (
                "State Only (no CL, no Map)",
                abl_dir / "ablation_st_only_seed0" / "summary.json",
                False,
            ),
            ("SSL: ST-JEPA Only", abl_dir / "ablation_jepa_only_seed0" / "summary.json", False),
            (
                "Hero-Aware FiLM (50\\% drop)",
                abl_dir / "ablation_hero_aware_seed0" / "summary.json",
                False,
            ),
            (
                "Temporal Rate: $1/60\\,\\mathrm{Hz}$",
                abl_dir / "ablation_rate_60s_seed0" / "summary.json",
                False,
            ),
        ]
        hi_a = [True, True, False, True, True, True]
        amat: list[list[float]] = []
        for _, sp, _ in abl_specs:
            r = read_json(sp)
            b1m = _as_map(_as_map(r.get("b1_retrieval")).get("event_tag_masked"))
            amat.append(
                [
                    _fval(b1m.get("recall_at_5")),
                    _fval(b1m.get("mAP")),
                    _fval(_as_map(_as_map(r.get("b4a_winprob")).get("frac_100")).get("log_loss")),
                    _fval(_as_map(_as_map(r.get("b4a_winprob")).get("frac_010")).get("auroc")),
                    _fval(
                        _as_map(_as_map(r.get("b4b_vaep")).get("frac_100")).get(
                            "macro_objective_auprc"
                        )
                    ),
                    _fval(_as_map(_as_map(r.get("b4c_teamfight")).get("k_5s")).get("auroc")),
                ]
            )
        abest = [
            max(row[i] for row in amat) if hi_a[i] else min(row[i] for row in amat)
            for i in range(6)
        ]
        alines = [
            "\\begin{tabular}{@{}l c c c c c c@{}}",
            "\\toprule",
            (
                "\\textbf{Ablation Arm (7.40 \\texttt{val})} & B1M R@5$\\uparrow$ "
                "& B1M mAP$\\uparrow$ & B4a NLL$\\downarrow$ & B4a$_{10\\%}$ AUC$\\uparrow$ "
                "& B4b AP$\\uparrow$ & B4c$_{5\\mathrm{s}}$$\\uparrow$ \\\\"
            ),
            "\\midrule",
        ]
        for ri, (lbl, _, add_mid) in enumerate(abl_specs):
            cells = [_fmt_cell(amat[ri][ci], abest[ci], -1, False) for ci in range(6)]
            alines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
            if add_mid:
                alines.append("\\midrule")
        alines.extend(["\\bottomrule", "\\end{tabular}"])
        p_abl = out_dir / "paper_ablations.tex"
        p_abl.write_text("\n".join(alines) + "\n", encoding="utf-8")
        written["paper_ablations_tex"] = p_abl

    # 5. Trilha A Fairness & Probing Diagnostics Table (pro_740 val)
    t_a_fair = results_root / "stage3_trilha_a" / "flat_stmae_fair_seed0" / "summary.json"
    t_a_diag = results_root / "stage3_trilha_a" / "diagnostics" / "summary.json"
    if t_a_fair.exists() and t_a_diag.exists():
        m_val = read_json(results_root / "stage15c" / "moba2vec_v3_seed0" / "summary.json")
        f_orig = read_json(results_root / "stage1a" / "flat_stmae_seed0" / "summary.json")
        f_fair = read_json(t_a_fair)
        diag = read_json(t_a_diag)
        l_reg = _as_map(diag.get("lgbm_regularized_b4a_val"))
        mlp = _as_map(diag.get("mlp_b4b_probe_moba2vec_val"))
        b3d = _as_map(diag.get("b3_distributional_moba2vec_val"))

        def _s(v: object) -> str:
            x = _fval(v)
            if x != x:
                return "---"
            txt = f"{x:.3f}"
            return txt[1:] if txt.startswith("0.") else txt

        def _fvals_model(r: Mapping[str, object]) -> list[float]:
            b1m = _as_map(_as_map(r.get("b1_retrieval")).get("event_tag_masked"))
            a100 = _as_map(_as_map(r.get("b4a_winprob")).get("frac_100"))
            a010 = _as_map(_as_map(r.get("b4a_winprob")).get("frac_010"))
            b100 = _as_map(_as_map(r.get("b4b_vaep")).get("frac_100"))
            b010 = _as_map(_as_map(r.get("b4b_vaep")).get("frac_010"))
            c5 = _as_map(_as_map(r.get("b4c_teamfight")).get("k_5s"))
            return [
                _fval(b1m.get("recall_at_5")),
                _fval(a100.get("log_loss")),
                _fval(a010.get("log_loss")),
                _fval(a010.get("ece")),
                _fval(b100.get("macro_objective_auprc")),
                _fval(b010.get("macro_objective_auprc")),
                _fval(c5.get("auroc")),
            ]

        fair_rows: list[tuple[str, list[float]]] = [
            ("\\flatmae{} (25 ep, bidir, 19.90M)", _fvals_model(f_orig)),
            ("\\flatmae{}-Fair (35 ep, causal, +CL, 20.31M)", _fvals_model(f_fair)),
            ("\\textbf{\\moba{} (Linear, 12.95M)}", _fvals_model(m_val)),
            (
                "\\moba{} + 2-Layer MLP (Frozen)",
                [
                    float("nan"),
                    float("nan"),
                    float("nan"),
                    float("nan"),
                    _fval(_as_map(mlp.get("frac_100")).get("macro_objective_auprc")),
                    _fval(_as_map(mlp.get("frac_010")).get("macro_objective_auprc")),
                    float("nan"),
                ],
            ),
            (
                "LightGBM 1\\,Hz Regularized (+EarlyStop)",
                [
                    float("nan"),
                    _fval(_as_map(l_reg.get("frac_100")).get("log_loss")),
                    _fval(_as_map(l_reg.get("frac_010")).get("log_loss")),
                    _fval(_as_map(l_reg.get("frac_010")).get("ece")),
                    float("nan"),
                    float("nan"),
                    float("nan"),
                ],
            ),
        ]
        hi_f = [True, False, False, False, True, True, True]
        best_f = [
            max(r[i] for _, r in fair_rows if r[i] == r[i])
            if hi_f[i]
            else min(r[i] for _, r in fair_rows if r[i] == r[i])
            for i in range(7)
        ]

        flines = [
            "\\begin{tabular}{@{}l c cc c cc c@{}}",
            "\\toprule",
            (
                "\\textbf{Fairness / Diagnostic Arm (7.40 \\texttt{val})} "
                "& B1M R@5$\\uparrow$ & B4a NLL$\\downarrow$ & B4a$_{10\\%}$ NLL$\\downarrow$ "
                "& ECE$_{10\\%}$$\\downarrow$ & B4b AP$\\uparrow$ "
                "& B4b$_{10\\%}$ AP$\\uparrow$ & B4c$_{5\\mathrm{s}}$$\\uparrow$ \\\\"
            ),
            "\\midrule",
        ]
        for lbl, vals in fair_rows:
            cells = [
                "---" if v != v else _fmt_cell(v, best_f[ci], -1, False)
                for ci, v in enumerate(vals)
            ]
            flines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
        flines.extend(["\\bottomrule", "\\end{tabular}"])
        p_fair = out_dir / "paper_fairness.tex"
        p_fair.write_text("\n".join(flines) + "\n", encoding="utf-8")
        written["paper_fairness_tex"] = p_fair

        # 6. Unified B3 Team Fingerprinting + S5xS5 Audit + Distributional Aggregation Table
        b3_audit_path = results_root / "stage2_audits" / "b3_lobby_order_audit" / "summary.json"
        s2_moba_path = results_root / "stage2" / "moba2vec_v3_s2_seed0" / "summary.json"
        s2_flat_path = results_root / "stage2" / "flat_stmae_s2_seed0" / "summary.json"
        if b3_audit_path.exists() and s2_moba_path.exists() and s2_flat_path.exists():
            b3_aud = _as_map(read_json(b3_audit_path).get("results"))
            s2_m = read_json(s2_moba_path)
            s2_f = read_json(s2_flat_path)

            def _ci_str(sub: Mapping[str, object], bold_val: bool = False) -> str:
                m = _s(sub.get("mAP"))
                ci_raw = sub.get("mAP_ci95")
                if isinstance(ci_raw, list) and len(ci_raw) == 2:
                    lo, hi = _s(ci_raw[0]), _s(ci_raw[1])
                    m_txt = f"\\textbf{{{m}}}" if bold_val else m
                    return f"{m_txt} [{lo},{hi}]"
                return f"\\textbf{{{m}}}" if bold_val else m

            f_orig_b3 = _as_map(
                _as_map(_as_map(b3_aud.get("flat_stmae")).get("original_pid_order")).get(
                    "b3b_confounder_controlled"
                )
            )
            f_perm_b3 = _as_map(
                _as_map(_as_map(b3_aud.get("flat_stmae")).get("permuted_s5_x_s5")).get(
                    "b3b_confounder_controlled"
                )
            )
            m_l2_b3 = _as_map(
                _as_map(s2_m.get("b3_match_encoder")).get("b3b_confounder_controlled")
            )
            m_mp_orig = _as_map(
                _as_map(_as_map(b3_aud.get("moba2vec_v3")).get("original_pid_order")).get(
                    "b3b_confounder_controlled"
                )
            )
            m_mp_perm = _as_map(
                _as_map(_as_map(b3_aud.get("moba2vec_v3")).get("permuted_s5_x_s5")).get(
                    "b3b_confounder_controlled"
                )
            )

            f_mp_cka = _as_map(s2_f.get("b3_mean_pool"))
            m_l2_cka = _as_map(s2_m.get("b3_match_encoder"))
            m_mp_cka = _as_map(s2_m.get("b3_mean_pool"))

            # Panel B: Distributional aggregators under identical evaluator (n=640)
            d_mp = _as_map(b3d.get("mean_pool"))
            d_ms = _as_map(b3d.get("mean_std_concat"))
            d_ot = _as_map(b3d.get("sinkhorn_ot"))
            d_gm = _as_map(b3d.get("gem_p3"))

            def _panel_b_row(
                lbl: str,
                entry: Mapping[str, object],
                *,
                best_r5: bool = False,
                best_map: bool = False,
                best_dcka: bool = False,
                best_ecka: bool = False,
                has_vec: bool = True,
            ) -> str:
                sub = _as_map(entry.get("b3b_confounder_controlled"))
                r5 = _s(sub.get("recall_at_5"))
                r5_p = f"\\textbf{{{r5}}}" if best_r5 else r5
                map_o = _ci_str(sub, bold_val=False)
                map_p = _ci_str(sub, bold_val=best_map)
                if has_vec:
                    dc = _s(entry.get("linear_cka_vs_draft"))
                    ec = _s(entry.get("linear_cka_vs_economy"))
                    dc_t = f"\\textbf{{{dc}}}" if best_dcka else dc
                    ec_t = f"\\textbf{{{ec}}}" if best_ecka else ec
                else:
                    dc_t, ec_t = "---", "---"
                return f"{lbl} & {r5} & {map_o} & {r5_p} & {map_p} & {dc_t} & {ec_t} \\\\"

            b3_lines = [
                "\\begin{tabular}{@{}l cc cc cc@{}}",
                "\\toprule",
                (
                    "& \\multicolumn{2}{c}{\\textbf{Original \\texttt{pid 0..9}}} "
                    "& \\multicolumn{2}{c}{\\textbf{Permuted $S_5{\\times}S_5$}} "
                    "& \\multicolumn{2}{c}{\\textbf{Lin.\\ CKA}$\\downarrow$} \\\\"
                ),
                "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
                (
                    "\\textbf{Model / Aggregator} & R@5$\\uparrow$ & mAP [95\\% CI]$\\uparrow$ "
                    "& R@5$\\uparrow$ & mAP [95\\% CI]$\\uparrow$ & Draft & Econ \\\\"
                ),
                "\\midrule",
                (
                    "\\multicolumn{7}{@{}l}{\\textit{Panel A: "
                    "$S_5{\\times}S_5$ Slot-Order Audit ($n{=}646$ queries)}} \\\\"
                ),
                (
                    f"\\flatmae{{}} (MeanPool) & {_s(f_orig_b3.get('recall_at_5'))} "
                    f"& {_ci_str(f_orig_b3)} & {_s(f_perm_b3.get('recall_at_5'))} "
                    f"& {_ci_str(f_perm_b3)} "
                    f"& {_s(f_mp_cka.get('linear_cka_vs_draft'))} "
                    f"& {_s(f_mp_cka.get('linear_cka_vs_economy'))} \\\\"
                ),
                (
                    f"\\moba{{}} (L2 Transf.) & {_s(m_l2_b3.get('recall_at_5'))} "
                    f"& {_ci_str(m_l2_b3)} & {_s(m_l2_b3.get('recall_at_5'))} "
                    f"& {_ci_str(m_l2_b3)} "
                    f"& \\textbf{{{_s(m_l2_cka.get('linear_cka_vs_draft'))}}} "
                    f"& {_s(m_l2_cka.get('linear_cka_vs_economy'))} \\\\"
                ),
                (
                    f"\\textbf{{\\moba{{}} (MeanPool)}} & {_s(m_mp_orig.get('recall_at_5'))} "
                    f"& {_ci_str(m_mp_orig)} "
                    f"& \\textbf{{{_s(m_mp_perm.get('recall_at_5'))}}} "
                    f"& {_ci_str(m_mp_perm, bold_val=True)} "
                    f"& {_s(m_mp_cka.get('linear_cka_vs_draft'))} "
                    f"& \\textbf{{{_s(m_mp_cka.get('linear_cka_vs_economy'))}}} \\\\"
                ),
                "\\midrule",
                (
                    "\\multicolumn{7}{@{}l}{\\textit{Panel B: "
                    "Training-Free Distributional Aggregators (Frozen \\moba{}, $n{=}640$)}} \\\\"
                ),
                _panel_b_row("\\moba{} (MeanPool)", d_mp, best_dcka=True, best_ecka=True),
                _panel_b_row("\\moba{} (Mean+Std)", d_ms),
                _panel_b_row("\\moba{} (Sinkhorn OT)", d_ot, has_vec=False),
                _panel_b_row(
                    "\\textbf{\\moba{} (GeM $p{=}3$)}",
                    d_gm,
                    best_r5=True,
                    best_map=True,
                ),
                "\\bottomrule",
                "\\end{tabular}",
            ]
            p_b3 = out_dir / "paper_b3.tex"
            p_b3.write_text("\n".join(b3_lines) + "\n", encoding="utf-8")
            written["paper_b3_tex"] = p_b3

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper Markdown and LaTeX tables.")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/tables"))
    args = parser.parse_args()

    written = generate_tables(args.results_root, args.out_dir)
    for key, path in written.items():
        print(f"Wrote {key} -> {path}")


if __name__ == "__main__":
    main()

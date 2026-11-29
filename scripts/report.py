#!/usr/bin/env python3
"""Aggregate results/<stage>/<run>/summary.json into Markdown and LaTeX paper tables."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import cast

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

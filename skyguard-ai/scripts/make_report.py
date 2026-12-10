"""Generate reports/results.md and publication figures from reports/results.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger

from skyguard.config import project_root


def _save_budget_chart(results: dict[str, Any], fig_dir: Path) -> Path:
    sweep = results["budget_sweep"]
    budgets = sorted(sweep.keys(), key=float)
    rules_rec = [sweep[b]["rules_only"]["event_recall"] * 100.0 for b in budgets]
    full_rec = [sweep[b]["full_system"]["event_recall"] * 100.0 for b in budgets]

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.plot(budgets, rules_rec, marker="o", linewidth=2, color="#64748b", label="Rules only")
    ax.plot(budgets, full_rec, marker="s", linewidth=2.5, color="#0f766e", label="Full system (+ LSTM)")
    ax.set_xlabel("False-alert budget (incidents / 1,000 station-hours)")
    ax.set_ylabel("Event-level recall (%)")
    ax.set_title("Test Event Recall vs. Fixed False-Alert Budget")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    out = fig_dir / "fig1_budget_recall.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def _save_fault_type_chart(results: dict[str, Any], fig_dir: Path) -> Path:
    ab = results["ablations_at_headline_budget"]
    rules_ft = ab["rules_only"]["by_fault_type"]
    full_ft = ab["full_system"]["by_fault_type"]
    ftypes = list(full_ft.keys())
    x = np.arange(len(ftypes))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=150)
    ax.bar(
        x - w / 2,
        [rules_ft[ft]["recall"] * 100.0 for ft in ftypes],
        width=w,
        color="#94a3b8",
        label="Rules only",
    )
    ax.bar(
        x + w / 2,
        [full_ft[ft]["recall"] * 100.0 for ft in ftypes],
        width=w,
        color="#0284c7",
        label="Full system (+ LSTM)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([ft.title() for ft in ftypes])
    ax.set_ylabel("Event-level recall (%)")
    ax.set_title(
        f"Test Recall by Fault Type (Budget = {results['headline_budget_per_1000h']} / 1,000h)"
    )
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    out = fig_dir / "fig2_fault_type_recall.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def _save_ablation_chart(results: dict[str, Any], fig_dir: Path) -> Path:
    ab = results["ablations_at_headline_budget"]
    keys = list(ab.keys())
    labels = [ab[k]["label"] for k in keys]
    recalls = [ab[k]["event_recall"] * 100.0 for k in keys]
    ctrls = [ab[k]["control_retention"] * 100.0 for k in keys]

    y = np.arange(len(keys))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=150)
    ax.barh(y - h / 2, recalls, height=h, color="#0f766e", label="Event recall (%)")
    ax.barh(y + h / 2, ctrls, height=h, color="#f59e0b", label="Control retention (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Percentage (%)")
    ax.set_title("Ablation Comparison on Test Split (Headline Budget 0.5 / 1,000h)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    out = fig_dir / "fig3_ablation_summary.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def _save_reliability_chart(results: dict[str, Any], fig_dir: Path) -> Path:
    cal = results["confidence_calibration_test"]
    bins = cal["bins"]
    preds = [b["mean_pred"] for b in bins]
    obs = [b["frac_pos"] for b in bins]

    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Perfect calibration")
    ax.plot(preds, obs, marker="o", linewidth=2, color="#7c3aed", label="FaultConfidenceModel")
    ax.set_xlabel("Mean predicted fault confidence")
    ax.set_ylabel("Observed fraction of true faults")
    ax.set_title(f"Test Confidence Reliability Curve (Brier = {cal['brier_score']:.4f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    out = fig_dir / "fig4_reliability_curve.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def build_markdown_report(results: dict[str, Any]) -> str:
    b_head = results["headline_budget_per_1000h"]
    ab = results["ablations_at_headline_budget"]
    cal = results["confidence_calibration_test"]

    lines = [
        "# SkyGuard AI — Honest Evaluation Report",
        "",
        f"- **Test span**: {results['test_station_hours']:.1f} station-hours (year 2016, touched once)",
        f"- **Headline false-alert budget**: {b_head} incidents per 1,000 station-hours (calibrated on validation)",
        f"- **Fault Confidence Brier Score (Test)**: `{cal['brier_score']:.4f}`",
        "- **Evaluation policy**: Strict event-level matching with **zero point adjustment**.",
        "",
        "## 1. Ablation Comparison at Headline Budget (0.5 / 1,000h)",
        "",
        "| System / Ablation | Event Recall | Median Delay | Localisation Acc | Control Retention | Test Clean FA/1000h (Confirmed) | Point PR-AUC (Ref) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, m in ab.items():
        del_str = f"{m['median_delay_minutes']:.0f} min" if m["median_delay_minutes"] is not None else "—"
        pr_str = (
            f"{m['point_pr_auc_reference_only']:.3f}"
            if m["point_pr_auc_reference_only"] is not None
            else "—"
        )
        lines.append(
            f"| {m['label']} | {m['event_recall']*100:.1f}% ({m['n_detected']}/{m['n_events']}) | "
            f"{del_str} | {m['localisation_accuracy']*100:.1f}% | "
            f"{m['control_retention']*100:.1f}% | "
            f"{m['test_clean_rate_confirmed_per_1000h']:.2f} | {pr_str} |"
        )

    lines.extend(["", "## 2. Per-Fault-Type Breakdown (Rules Only vs. Full System)", ""])
    lines.append(
        "| Fault Type | Rules Recall | Rules Delay | Full System Recall | Full Delay | Full Localisation |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    r_ft = ab["rules_only"]["by_fault_type"]
    f_ft = ab["full_system"]["by_fault_type"]
    for ftype in f_ft:
        rd = f"{r_ft[ftype]['median_delay_reports']:.1f} steps" if r_ft[ftype]["median_delay_reports"] is not None else "—"
        fd = f"{f_ft[ftype]['median_delay_reports']:.1f} steps" if f_ft[ftype]["median_delay_reports"] is not None else "—"
        fl = f"{f_ft[ftype]['localisation_accuracy']*100:.1f}%" if f_ft[ftype]["localisation_accuracy"] is not None else "—"
        lines.append(
            f"| {ftype.title()} | {r_ft[ftype]['recall']*100:.1f}% | {rd} | "
            f"{f_ft[ftype]['recall']*100:.1f}% | {fd} | {fl} |"
        )

    lines.extend(["", "## 3. Budget Sweep (0.25, 0.5, 1.0 per 1,000 station-hours)", ""])
    lines.append("| Budget (/1000h) | Rules Recall | Rules Clean FA/1000h | Full System Recall | Full Clean FA/1000h (Confirmed) |")
    lines.append("|---:|---:|---:|---:|---:|")
    for b in sorted(results["budget_sweep"].keys(), key=float):
        rm = results["budget_sweep"][b]["rules_only"]
        fm = results["budget_sweep"][b]["full_system"]
        lines.append(
            f"| {b} | {rm['event_recall']*100:.1f}% | {rm['test_clean_rate_confirmed_per_1000h']:.2f} | "
            f"{fm['event_recall']*100:.1f}% | {fm['test_clean_rate_confirmed_per_1000h']:.2f} |"
        )

    lines.extend(["", "## 4. Natural Episodes (Excluded from All Fits)", ""])
    for ep in results["natural_episodes"]["episodes"]:
        lines.append(f"### {ep['label']}")
        for skey in ("rules_only", "no_baseline_freeze", "full_system"):
            sres = ep["systems"][skey]
            inc_desc = (
                ", ".join(
                    f"{i['channel']}:{i['final_state']}({'->'.join(i['revisions'])})"
                    for i in sres["incidents"]
                )
                or "No incidents opened"
            )
            lines.append(f"- **{skey}**: {sres['n_incidents_in_episode']} incidents -> {inc_desc}")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    root = project_root()
    with (root / "reports" / "results.json").open("r", encoding="utf-8") as f:
        results = json.load(f)

    fig_dir = root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _save_budget_chart(results, fig_dir)
    _save_fault_type_chart(results, fig_dir)
    _save_ablation_chart(results, fig_dir)
    _save_reliability_chart(results, fig_dir)

    md = build_markdown_report(results)
    md_path = root / "reports" / "results.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write(md)
    logger.info("Generated {} and 4 figures in {}", md_path, fig_dir)


if __name__ == "__main__":
    main()

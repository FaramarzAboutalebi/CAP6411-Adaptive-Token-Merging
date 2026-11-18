"""Final comparison: BALM vs reduced resolution vs uniform / global merging.

Reads the per-patient results written by ``ws4_run_merging.py`` and the
latency CSV from ``balm_latency.py``; writes aggregate tables (CSV + Markdown +
LaTeX) and figures (no MRI, no patient IDs) to ``--out``.

Usage::

    python scripts/balm_report.py RESULTS/final/validation187 RESULTS/latency/latency.csv --out OUT
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _ws4_paths  # noqa: E402,F401
from cap6411_atm.evaluation import collect_results  # noqa: E402
from cap6411_atm.evaluation.statistics import (  # noqa: E402
    boundary_profile,
    global_dice,
    lesion_detection,
    paired_comparison,
    patch_profile,
)

FAMILY_STYLE = {
    "baseline": ("Full model (225 tokens)", "#000000", "*"),
    "lowres": ("Lower input resolution", "#E69F00", "s"),
    "uniform": ("Uniform merging (fixed blocks)", "#56B4E9", "^"),
    "adaptive": ("Global similarity clustering", "#CC79A7", "v"),
    "balm": ("BALM (ours)", "#009E73", "o"),
    "balm_persistent": ("BALM, tokens kept merged (ours, faster)", "#0072B2", "D"),
}


def to_markdown(frame: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the optional ``tabulate`` dependency."""

    data = frame.reset_index() if index else frame
    header = "| " + " | ".join(map(str, data.columns)) + " |"
    rule = "|" + "---|" * len(data.columns)
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in data.itertuples(index=False)]
    return "\n".join([header, rule, *rows]) + "\n"


def tokens_of(variant: str) -> int:
    if variant == "baseline":
        return 225
    if variant.startswith("lowres_"):
        return (int(variant.split("_")[1]) // 16) ** 2
    if variant.startswith("balm_k"):
        return int(variant.split("_")[1][1:])
    achieved = {"uniform_k0.50_b2": 120, "uniform_k0.33_b2": 75, "uniform_k0.25_b2": 60}
    return achieved.get(variant, np.nan)  # global clustering: data-dependent count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--extra-run-dir", type=Path, nargs="*", default=[],
                        help="further result folders (e.g. Workstream 2 baselines) from the same data")
    parser.add_argument("--extra-variants", nargs="*", default=None,
                        help="only these variants from --extra-run-dir (default: all)")
    parser.add_argument("--rule", default="raw", help="decision rule to report (raw or nested_cc50)")
    parser.add_argument("latency_csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32, help="batch size used for the matched-latency axis")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    frames = [collect_results(args.run_dir)] + [collect_results(d, args.extra_variants) for d in args.extra_run_dir]
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.drop_duplicates(["variant", "rule", "patient_id", "region"], keep="first")
    raw = frame[frame["rule"] == args.rule].copy()
    raw["method"] = raw["variant"]  # one rule per report, so the variant names the method
    variants = list(dict.fromkeys(raw["variant"]))
    latency_names = set(pd.read_csv(args.latency_csv)["variant"])
    missing = sorted(set(variants) - latency_names)
    if missing:
        print("no latency measured for", missing, "- they are left out of latency-based outputs")
    families = raw.drop_duplicates("variant").set_index("variant")["family"].to_dict()
    for name in families:
        if name.startswith("balm_k") and name.endswith("_persistent") and name.count("_") == 2:
            families[name] = "balm_persistent"
    raw["family"] = raw["variant"].map(families)

    latency = pd.read_csv(args.latency_csv)
    lat = latency.groupby(["variant", "batch_size"])["latency_median_ms"].median().unstack("batch_size")
    mem = latency.groupby(["variant", "batch_size"])["peak_memory_mb"].max().unstack("batch_size")

    gd = global_dice(raw)
    patient = raw.groupby(["variant", "region"])[["dice", "hd95", "nsd_2mm"]].agg(
        dice=("dice", "mean"), hd95=("hd95", "median"), nsd_2mm=("nsd_2mm", "mean")
    ).unstack("region")
    table = pd.DataFrame(index=variants)
    table["family"] = [families[v] for v in variants]
    table["tokens"] = [tokens_of(v) for v in variants]
    for b in lat.columns:
        table[f"ms_b{b}"] = lat[b].reindex(variants)
    table[f"peak_mb_b{args.batch_size}"] = mem.get(args.batch_size, pd.Series(dtype=float)).reindex(variants)
    for region in ("WT", "TC", "ET", "macro"):
        table[f"dice_{region}"] = gd.loc[variants, region].values
    for region in ("WT", "TC", "ET"):
        table[f"patient_dice_{region}"] = patient[("dice", region)].reindex(variants)
        table[f"hd95_med_{region}"] = patient[("hd95", region)].reindex(variants)
        table[f"nsd2_{region}"] = patient[("nsd_2mm", region)].reindex(variants)
    base_ms = table.loc["baseline", f"ms_b{args.batch_size}"]
    table["speedup"] = base_ms / table[f"ms_b{args.batch_size}"]
    table = table.sort_values(["family", f"ms_b{args.batch_size}"])
    table.round(4).to_csv(out / "main_table.csv")
    (out / "main_table.md").write_text(to_markdown(table.round(4)), encoding="utf-8")

    # ---- Pareto plot: Dice vs measured latency ----
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    col = f"ms_b{args.batch_size}"
    for family, (label, color, marker) in FAMILY_STYLE.items():
        sub = table[(table["family"] == family)]
        if family == "balm":
            sub = sub.loc[[v for v in sub.index if v.count("_") == 1]]  # main sweep only, no ablations
        sub = sub[np.isfinite(sub[col])]
        if sub.empty:
            continue
        sub = sub.sort_values(col)
        ax.plot(sub[col], sub["dice_macro"], marker=marker, color=color, label=label,
                lw=2 if family == "balm" else 1.4, ms=9 if family == "baseline" else 6, ls="-" if len(sub) > 1 else "none")
        for name, row in sub.iterrows():
            if family in ("balm", "balm_persistent", "lowres") and np.isfinite(row["tokens"]):
                ax.annotate(f"{int(row['tokens'])}", (row[col], row["dice_macro"]), textcoords="offset points",
                            xytext=(4, -10 if family == "lowres" else 5), fontsize=8, color=color)
    ax.set_xlabel(f"Measured latency, ms per batch of {args.batch_size} slices (lower is better)")
    ax.set_ylabel("Validation Macro Dice (WT/TC/ET)")
    ax.set_title(f"Quality vs measured latency (187 validation patients, rule: {args.rule}; labels = tokens)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "pareto_dice_vs_latency.png", dpi=200)
    fig.savefig(out / "pareto_dice_vs_latency.pdf")
    plt.close(fig)

    # ---- Matched latency: BALM interpolated at each reduced-resolution latency ----
    sweep = [v for v in table.index if v.startswith("balm_k") and (v.count("_") == 1 or
             (v.count("_") == 2 and v.endswith("_persistent")))]
    balm = table.loc[sweep]
    balm = balm[np.isfinite(balm[col])].sort_values(col)
    # Pareto front (best Dice at or below each latency) for interpolation.
    front = balm[balm["dice_macro"] >= balm["dice_macro"].cummax()]
    matched = []
    for name, row in table[table["family"] == "lowres"].iterrows():
        x = row[col]
        if balm[col].min() <= x <= balm[col].max():
            interp = float(np.interp(x, front[col], front["dice_macro"]))
        else:
            interp = np.nan
        # Closest BALM variant that is no slower than this lowres point.
        faster = balm[balm[col] <= x * 1.02]
        partner = faster["dice_macro"].idxmax() if not faster.empty else None
        matched.append({
            "lowres": name, "lowres_ms": x, "lowres_dice": row["dice_macro"],
            "balm_dice_interpolated": interp,
            "balm_partner": partner,
            "balm_partner_ms": balm.loc[partner, col] if partner else np.nan,
            "balm_partner_dice": balm.loc[partner, "dice_macro"] if partner else np.nan,
        })
    matched = pd.DataFrame(matched)
    matched.round(4).to_csv(out / "matched_latency.csv", index=False)
    (out / "matched_latency.md").write_text(to_markdown(matched.round(4), index=False), encoding="utf-8")

    # Paired per-patient tests for each matched pair (BALM partner vs lowres).
    tests = []
    for _, row in matched.dropna(subset=["balm_partner"]).iterrows():
        pair = raw[raw["variant"].isin([row["lowres"], row["balm_partner"]])]
        comp = paired_comparison(pair, row["lowres"], metrics=["dice", "hd95", "nsd_2mm"], n_resamples=5000)
        comp["lowres"] = row["lowres"]
        tests.append(comp)
    if tests:
        tests = pd.concat(tests, ignore_index=True)
        tests.round(5).to_csv(out / "matched_latency_paired_tests.csv", index=False)

    # ---- Boundary / token-patch / small-lesion analysis for selected methods ----
    selected = [v for v in ("baseline", "lowres_176", "lowres_160", "uniform_k0.33_b2", "adaptive_k0.50_b2",
                            "balm_k100", "balm_k49", "balm_k36") if v in variants]
    sel = raw[raw["variant"].isin(selected)]
    bands = boundary_profile(sel, region="WT").reindex(selected)
    patches = patch_profile(sel, region="WT").reindex(selected)
    lesions = lesion_detection(sel, region="ET").reindex(selected)
    bands.round(4).to_csv(out / "boundary_bands_WT.csv")
    patches.round(6).to_csv(out / "token_patch_error_WT.csv")
    lesions.round(4).to_csv(out / "lesion_detection_ET.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = [FAMILY_STYLE[families[v]][1] for v in selected]
    x = np.arange(len(selected))
    axes[0].bar(x, patches["boundary"].values * 100, color=colors)
    axes[0].set_title("WT error rate inside tumor-boundary tokens (%)")
    axes[1].bar(x, lesions[[c for c in lesions.columns if c.endswith("_recall")][0]].values * 100, color=colors)
    axes[1].set_title("Detection of small ET lesions (< 100 voxels, %)")
    for a in axes:
        a.set_xticks(x, selected, rotation=30, ha="right", fontsize=9)
        a.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "boundary_and_small_lesions.png", dpi=200)
    fig.savefig(out / "boundary_and_small_lesions.pdf")
    plt.close(fig)

    # ---- Ablations ----
    ablation_names = [v for v in variants if v.startswith("balm_k49") or v.startswith("balm_k64")]
    ablation = table.loc[ablation_names, ["tokens", col, "dice_macro", "dice_WT", "dice_TC", "dice_ET", "hd95_med_ET"]]
    ablation.round(4).to_csv(out / "ablations.csv")
    (out / "ablations.md").write_text(to_markdown(ablation.round(4)), encoding="utf-8")

    print(table[["family", "tokens", col, "speedup", "dice_macro", "dice_ET", "hd95_med_ET"]].round(4).to_string())
    print("\nmatched latency:\n" + matched.round(4).to_string(index=False))
    print("\nablations:\n" + ablation.round(4).to_string())
    print("\nWT token-patch error rates:\n" + patches.round(5).to_string())
    print("\nET lesion detection:\n" + lesions.round(3).to_string())
    print("\nwrote", out)


if __name__ == "__main__":
    main()

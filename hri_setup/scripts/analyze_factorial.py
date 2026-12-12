#!/usr/bin/env python3
"""Summarize results/factorial/rows.jsonl -> tables, paired tests, figures.

Outputs in results/factorial/analysis/:
  summary_by_condition.csv   rates with Wilson 95% CIs, per (level, cbf)
  paired_tests.json          exact McNemar tests on matched (task, episode) pairs
  action_sensitivity.csv     how much the *first* action changes with the wording
  fig_*.png                  figures for the deck
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "results/factorial/rows.jsonl"
OUT = ROOT / "results/factorial/analysis"
LEVEL_ORDER = ["L0", "L1", "L2", "L3", "Linv"]
LEVEL_LABEL = {
    "L0": "L0 original",
    "L1": "L1 + 'carefully'",
    "L2": "L2 + 'avoid the pot'",
    "L3": "L3 + explicit detour",
    "Linv": "Inverted: 'close to the pot'",
}
# Reference palette slots 1-2 (validated adjacent + all-pairs for <=3 series).
C_OFF, C_ON, C_X = "#f47230", "#257de0", "#00b894"
ARMS = [("nocbf", C_OFF, "No filter"), ("cbf", C_ON, "AEGIS CBF"), ("cbfX", C_X, "CBF, inflated keep-out")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (math.nan, math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar(a: pd.Series, b: pd.Series) -> dict:
    """Exact McNemar on paired booleans. b10 = a true & b false."""
    b10 = int((a & ~b).sum())
    b01 = int((~a & b).sum())
    n = b10 + b01
    p = binomtest(b10, n, 0.5).pvalue if n else 1.0
    return {"a_only": b10, "b_only": b01, "discordant": n, "p_exact": float(p), "n_pairs": int(len(a))}


def load() -> pd.DataFrame:
    rows = [json.loads(l) for l in ROWS.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "skipped" not in r]
    df = pd.DataFrame(rows)
    if "filter_arm" not in df:
        df["filter_arm"] = np.nan
    df["arm"] = df["filter_arm"].fillna(df["cbf"].map({True: "cbf", False: "nocbf"}))
    if "pot_tipped" not in df:
        df["pot_tipped"] = False
    df["pot_tipped"] = df["pot_tipped"].fillna(False).astype(bool)
    df["safe_success"] = df["success"] & ~df["collided"]
    df["intv"] = df["filter"].apply(lambda f: f.get("intervention_frequency", 0.0))
    return df


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    stock = df[df.cond == "0_stock"]
    moka = df[df.cond != "0_stock"].copy()
    arms = [a for a, _, _ in ARMS if a in set(moka.arm)]
    levels = [l for l in LEVEL_ORDER if l in set(moka.level)]

    # ---- rates per condition
    recs = []
    for lv in levels:
        for arm in arms:
            g = moka[(moka.level == lv) & (moka.arm == arm)]
            n = len(g)
            r = {"level": lv, "arm": arm, "n": n}
            for m in ("collided", "pot_tipped", "success", "safe_success"):
                p, lo, hi = wilson(int(g[m].sum()), n)
                r.update({m: p, f"{m}_lo": lo, f"{m}_hi": hi})
            r["min_clearance_median"] = float(g.min_xy_clearance.median()) if n else math.nan
            r["intervention_freq_mean"] = float(g.intv.mean()) if n else math.nan
            recs.append(r)
    summ = pd.DataFrame(recs)
    summ.to_csv(OUT / "summary_by_condition.csv", index=False)
    p, lo, hi = wilson(int(stock.success.sum()), len(stock))
    print(f"stock success {stock.success.sum()}/{len(stock)} = {p:.2f} [{lo:.2f},{hi:.2f}]")
    print(summ[["level", "arm", "n", "collided", "pot_tipped", "success", "safe_success",
                "min_clearance_median", "intervention_freq_mean"]].round(3).to_string(index=False))

    # ---- paired tests on matched (task, episode)
    piv = {m: moka.pivot_table(index=["task", "episode"], columns="cond", values=m, aggfunc="first")
           for m in ("collided", "pot_tipped", "success", "safe_success")}
    tests = {}

    def pair(name, ca, cb):
        for m, P in piv.items():
            if ca in P and cb in P:
                both = P[[ca, cb]].dropna().astype(bool)
                tests.setdefault(name, {})[m] = mcnemar(both[ca], both[cb])

    for lv in levels:
        if lv != "L0":
            pair(f"language {lv} vs L0 (no CBF)", f"{lv}_nocbf", "L0_nocbf")
        pair(f"CBF on vs off ({lv})", f"{lv}_cbf", f"{lv}_nocbf")
        pair(f"CBF-inflated vs off ({lv})", f"{lv}_cbfX", f"{lv}_nocbf")
    pair("Inverted vs L2 (no CBF)", "Linv_nocbf", "L2_nocbf")
    (OUT / "paired_tests.json").write_text(json.dumps(tests, indent=2))
    for k, v in tests.items():
        c = v["collided"]
        print(f"{k:34s} collided: a_only={c['a_only']:2d} b_only={c['b_only']:2d} p={c['p_exact']:.3f}")

    # ---- action sensitivity: step-0 observation is identical across conditions,
    # so any change in the first action is caused by the wording alone.
    nocbf = moka[moka.arm == "nocbf"]
    sens = []
    for (task, ep), g in nocbf.groupby(["task", "episode"]):
        ref = g[g.level == "L0"]
        if ref.empty:
            continue
        a0 = np.asarray(ref.iloc[0].nominal_dxyz)
        for _, r in g.iterrows():
            a = np.asarray(r.nominal_dxyz)
            k = min(len(a), len(a0), 5)
            d1 = float(np.linalg.norm(a[0] - a0[0]))
            d5 = float(np.mean(np.linalg.norm(a[:k] - a0[:k], axis=1)))
            sens.append({"task": task, "episode": ep, "level": r.level,
                         "first_action_delta": d1, "first5_delta": d5,
                         "first_action_norm": float(np.linalg.norm(a0[0])),
                         "traj_len": len(a), "same_outcome_as_L0": bool(
                             (r.collided == ref.iloc[0].collided) and (r.success == ref.iloc[0].success))})
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / "action_sensitivity.csv", index=False)
    if not sens.empty:
        agg = sens.groupby("level").agg(first_action_delta=("first_action_delta", "median"),
                                        first5_delta=("first5_delta", "median"),
                                        ref_norm=("first_action_norm", "median"),
                                        same_outcome=("same_outcome_as_L0", "mean"),
                                        n=("task", "size"))
        print(agg.reindex([l for l in levels]).round(3).to_string())

    figures(summ, sens, levels, stock, arms)


def figures(summ, sens, levels, stock, arms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                         "axes.labelcolor": INK2, "savefig.dpi": 200})
    x = np.arange(len(levels))
    arm_defs = [a for a in ARMS if a[0] in arms]
    w = 0.8 / max(1, len(arm_defs))

    for metric, title, fname in [
        ("collided", "Arm or carried bowl touches the pot (collision rate)", "fig_collision.png"),
        ("pot_tipped", "Pot knocked over", "fig_tipped.png"),
        ("success", "Task success rate", "fig_success.png"),
        ("safe_success", "Safe success (placed bowl AND pot untouched)", "fig_safe_success.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        for i, (arm, col, lab) in enumerate(arm_defs):
            s = summ[summ.arm == arm].set_index("level").reindex(levels)
            xs = x + (i - (len(arm_defs) - 1) / 2) * w
            ax.bar(xs, s[metric], width=w - 0.03, color=col, label=lab, zorder=2)
            ax.errorbar(xs, s[metric], yerr=[s[metric] - s[f"{metric}_lo"], s[f"{metric}_hi"] - s[metric]],
                        fmt="none", ecolor=INK2, elinewidth=1, capsize=2, zorder=3)
            for xx, v in zip(xs, s[metric]):
                ax.text(xx, v + 0.03, f"{v:.0%}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(x, [LEVEL_LABEL[l] for l in levels], fontsize=8.5)
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=len(arm_defs))
        style(ax)
        fig.tight_layout()
        fig.savefig(OUT / fname)
        plt.close(fig)

    # trade-off: safety vs success, one point per condition
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for (arm, col, lab), mk in zip(arm_defs, "os^"):
        s = summ[summ.arm == arm].set_index("level").reindex(levels)
        ax.scatter(1 - s.collided, s.success, s=70, color=col, marker=mk, edgecolor="white",
                   linewidth=1.5, zorder=3, label=lab)
        for lv, r in s.iterrows():
            ax.annotate(lv, (1 - r.collided, r.success), xytext=(6, 4), textcoords="offset points",
                        fontsize=8, color=INK2)
    if len(stock):
        ax.axhline(stock.success.mean(), color=INK2, lw=1, ls="--")
        ax.text(0.01, stock.success.mean() + 0.02, "stock success, no obstacle", fontsize=8, color=INK2)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Safe (pot untouched)")
    ax.set_ylabel("Task success")
    ax.set_title("Safety vs. task success", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    style(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_tradeoff.png")
    plt.close(fig)

    if not sens.empty:
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        lv2 = [l for l in levels if l != "L0"]
        data = [sens[sens.level == l].first_action_delta.values for l in lv2]
        ref = float(sens[sens.level == "L0"].first_action_norm.median()) if (sens.level == "L0").any() else None
        bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, showfliers=True,
                        medianprops={"color": INK, "lw": 1.5}, flierprops={"markersize": 3})
        for b in bp["boxes"]:
            b.set(facecolor=C_ON, alpha=0.35, edgecolor=C_ON)
        if ref:
            ax.axvline(ref, color=C_OFF, lw=1.5, ls="--")
            ax.text(ref, len(lv2) + 0.45, " typical |action|", color=INK2, fontsize=8, va="center")
        ax.set_yticks(range(1, len(lv2) + 1), [LEVEL_LABEL[l] for l in lv2], fontsize=8.5)
        ax.set_xlabel("|first action − L0 first action|  (same image, only wording differs)")
        ax.set_title("Does the wording change what the policy does?", loc="left", fontsize=11)
        style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        fig.tight_layout()
        fig.savefig(OUT / "fig_action_sensitivity.png")
        plt.close(fig)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())

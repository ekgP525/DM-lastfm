"""그림 1 (H1)과 그림 2 (H2) → results/figures/fig1_rwr_restart.{pdf,png}, fig2_beta_tradeoff.{pdf,png}

입력 (모두 seed 0 validation)
- results/analysis/restart_overlap.csv, methods_val.csv: scripts/rwr_analysis.py
- results/tune_rwr.csv, tune_rwr_b375.csv, tune_rwr_ext.csv, tune_p3.csv: README의 tune.py 명령

그림 1: restart별 RWR (a) 추천 평균 인기도 (b) 인기순·3걸음 P3 top-10과의 겹침 (c) NDCG@10
        실선 = 보정 없음(β 0), 점선 = 인기도 보정(β 0.375)
그림 2: 롱테일 비율 대 NDCG@10. 선 위의 점 = β 0 → 0.75. 단독 점 = 확정값 MF·Item-CF·인기순

예)
  python scripts/fig_rwr.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
INK = "#52514e"
REF = "#8a8984"
BLUE = "#1b64be"
LIGHT = "#84b9f3"
ORANGE = "#d9730d"
BETA = 0.375
DASH = (0, (3, 2))


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10, color="#0b0b0b")
    ax.set_xlabel(xlabel, fontsize=9, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK)
    ax.tick_params(labelsize=8, colors=INK, length=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.grid(True, color="#ecebe7", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print(f"saved {out / name}.pdf")


def fig1(ov: pd.DataFrame, meth: pd.DataFrame) -> None:
    line = dict(marker="o", ms=4, markeredgecolor="white", markeredgewidth=0.7, zorder=3)
    b0, b1 = ov[ov["beta"] == 0].sort_values("restart"), ov[ov["beta"] == BETA].sort_values("restart")
    m = meth.set_index("method")
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), constrained_layout=True)

    ax = axes[0]
    ax.plot(b0["restart"], b0["avg_popularity"], color=BLUE, lw=2, **line)
    ax.plot(b1["restart"], b1["avg_popularity"], color=BLUE, lw=1.4, ls=DASH, **line)
    for name, label, va in (("인기순", "Popularity", "bottom"), ("P3 α1 β0", "P3 (3 steps)", "top"),
                            ("P3 α1 β0.375", f"P3, β {BETA}", "top")):
        y = m.loc[name, "avg_popularity"]
        ax.axhline(y, color=REF, lw=0.8, ls=":", zorder=1)
        ax.text(0.5, y + (4 if va == "bottom" else -4), f"{label} {y:.0f}", fontsize=7, color=INK,
                ha="center", va=va)
    ax.set_ylim(120, 335)
    style(ax, "(a) Popularity of recommended artists", "Restart probability c",
          "Avg. training listeners of top-10")

    ax = axes[1]
    ax.plot(b0["restart"], b0["overlap_p3"], color=BLUE, lw=2, **line)
    ax.plot(b1["restart"], b1["overlap_p3"], color=BLUE, lw=1.4, ls=DASH, **line)
    ax.plot(b0["restart"], b0["overlap_popularity"], color=ORANGE, lw=2, **line)
    ax.plot(b1["restart"], b1["overlap_popularity"], color=ORANGE, lw=1.4, ls=DASH, **line)
    ax.text(0.45, 0.80, "vs P3 (3 steps)", fontsize=7.5, color=BLUE)
    ax.text(0.45, 0.50, "vs Popularity", fontsize=7.5, color=ORANGE)
    ax.set_ylim(0, 1.05)
    style(ax, "(b) Top-10 overlap with reference lists", "Restart probability c", "Shared artists / 10")

    ax = axes[2]
    ax.plot(b0["restart"], b0["ndcg@10"], color=BLUE, lw=2, **line)
    ax.plot(b1["restart"], b1["ndcg@10"], color=BLUE, lw=1.4, ls=DASH, **line)
    y = m.loc["인기순", "ndcg@10"]
    ax.axhline(y, color=REF, lw=0.8, ls=":", zorder=1)
    ax.text(0.9, y + 0.002, f"Popularity {y:.3f}", fontsize=7, color=INK, ha="right", va="bottom")
    ax.set_ylim(0, max(b1["ndcg@10"].max(), b0["ndcg@10"].max()) * 1.15)
    style(ax, "(c) Accuracy", "Restart probability c", "NDCG@10")

    handles = [Line2D([], [], color=INK, lw=2, label="RWR, no correction (β 0)"),
               Line2D([], [], color=INK, lw=1.4, ls=DASH, label=f"RWR, popularity correction (β {BETA})")]
    axes[2].legend(handles=handles, fontsize=7, frameon=False, loc="lower right")
    fig.text(0.5, -0.04, "Small c = longer walks. P3 lists use α 1 and the same β as the RWR line. "
             "Seed 0, validation split.", ha="center", fontsize=7, color=INK)
    save(fig, "fig1_rwr_restart")


def fig2(meth: pd.DataFrame) -> None:
    rwr = pd.concat([pd.read_csv(ROOT / "results" / f) for f in ("tune_rwr.csv", "tune_rwr_b375.csv", "tune_rwr_ext.csv")])
    p3 = pd.read_csv(ROOT / "results" / "tune_p3.csv")
    curves = [("RWR, c 0.9", rwr[rwr["restart"] == 0.9], BLUE, 2.0, "-"),
              ("RWR, c 0.3", rwr[rwr["restart"] == 0.3], LIGHT, 1.4, "-"),
              ("RP3β, α 0.75", p3[p3["alpha"] == 0.75], ORANGE, 2.0, DASH)]
    fig, ax = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
    for label, d, color, lw, ls in curves:
        d = d[d["beta"] <= 0.75].sort_values("beta")
        ax.plot(d["tail_ratio"], d["ndcg@10"], color=color, lw=lw, ls=ls, marker="o", ms=4,
                markeredgecolor="white", markeredgewidth=0.7, label=label, zorder=3)
        if label == "RWR, c 0.9":
            for _, r in d.iterrows():
                if r["beta"] == 0.25:   # 다른 선과 겹쳐서 라벨 생략 (아래 설명의 순서로 읽음)
                    continue
                off = {0.0: (4, -11), 0.375: (2, 7), 0.5: (5, 4), 0.75: (5, 4)}[r["beta"]]
                ax.annotate(f"β {r['beta']:g}", (r["tail_ratio"], r["ndcg@10"]), xytext=off,
                            textcoords="offset points", fontsize=7, color=INK)
    m = meth.set_index("method")
    for name, label, off in (("MF 확정값", "MF", (-6, 0)), ("Item-CF k2000", "Item-CF", (6, -12)),
                             ("인기순", "Popularity", (6, -9))):
        x, y = m.loc[name, "tail_ratio"], m.loc[name, "ndcg@10"]
        ax.scatter([x], [y], marker="D", s=28, color=INK, zorder=4)
        ax.annotate(label, (x, y), xytext=off, textcoords="offset points", fontsize=7.5, color=INK,
                    ha="right" if off[0] < 0 else "left", va="center")
    style(ax, "Accuracy vs. long-tail share", "Tail share of top-10 (non-head artists)", "NDCG@10")
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.text(0.5, -0.04, "Points on each line: β = 0, 0.25, 0.375, 0.5, 0.75 (left to right). "
             "Seed 0, validation split.", ha="center", fontsize=7, color=INK)
    save(fig, "fig2_beta_tradeoff")


def main() -> None:
    ov = pd.read_csv(ROOT / "results" / "analysis" / "restart_overlap.csv")
    meth = pd.read_csv(ROOT / "results" / "analysis" / "methods_val.csv")
    fig1(ov, meth)
    fig2(meth)


if __name__ == "__main__":
    main()

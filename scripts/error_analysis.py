"""Error analysis: test 단계 사용자별 NDCG@10을 사용자의 주류 성향 4분위로 나눠 방법별로 비교한다
→ results/tables/error_mainstream.{md,csv}.

주류 성향 = 사용자의 학습(train + val) 아티스트들의 평균 학습 청취자 수. seed마다 분할을 다시 만들어 계산하고
seed 5개 평균을 낸다. 분위별 "추천 불가 test 비율" = test 아티스트 중 학습 청취자가 없는 비율.
입력은 run_test_all.sh가 만든 results/per_user_<이름>_test_s<seed>_all.csv.

예)
  python scripts/error_analysis.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from lastfm_rec.data import load_user_artists, preprocess  # noqa: E402
from lastfm_rec.split import split_per_user  # noqa: E402

RESULTS = ROOT / "results"
METHODS = {"Popularity": "popularity", "MF": "mf_final", "ItemCF": "itemcf_final",
           "RWR_beta0": "rwr_beta0_final", "RWR": "rwr_final", "RP3beta": "p3_final"}
QUARTILES = ["Q1 (niche)", "Q2", "Q3", "Q4 (mainstream)"]
SEEDS = range(5)


def main() -> None:
    enc, _ = preprocess(load_user_artists())
    rows, zero, groups = [], [], []
    for seed in SEEDS:
        sp = split_per_user(enc.interactions, seed=seed)
        fit = pd.concat([sp.train, sp.val])  # test 단계 학습 데이터
        pop = fit.groupby("i").size()
        mainstream = fit.assign(p=fit["i"].map(pop)).groupby("u")["p"].mean()
        q = pd.qcut(mainstream, 4, labels=QUARTILES).rename("q")
        reach = sp.test.assign(reach=sp.test["i"].map(pop).fillna(0) > 0)
        unreach = (1 - reach.groupby("u")["reach"].mean()).rename("unreach")
        g = pd.concat([q, unreach, mainstream.rename("mainstream")], axis=1)
        groups.append(g.groupby("q", observed=True)[["unreach", "mainstream"]].mean().assign(seed=seed))
        for name, stem in METHODS.items():
            pu = pd.read_csv(RESULTS / f"per_user_{stem}_test_s{seed}_all.csv", index_col="u")
            by_q = pu.join(q).groupby("q", observed=True)["ndcg"].mean()
            rows += [{"seed": seed, "method": name, "q": k, "ndcg": v} for k, v in by_q.items()]
            zero.append({"seed": seed, "method": name, "zero_hit": (pu["ndcg"] == 0).mean()})

    table = (pd.DataFrame(rows).groupby(["method", "q"], observed=True)["ndcg"].mean()
             .unstack("q").loc[list(METHODS), QUARTILES])
    table["zero_hit"] = pd.DataFrame(zero).groupby("method")["zero_hit"].mean()
    grp = pd.concat(groups).groupby(level=0)[["unreach", "mainstream"]].mean().loc[QUARTILES]

    out_dir = RESULTS / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "error_mainstream.csv")
    header = "| Method | " + " | ".join(QUARTILES) + " | Users with 0 hits |"
    lines = [header, "|" + " --- |" * (len(QUARTILES) + 2)]
    for m, r in table.iterrows():
        lines.append(f"| {m} | " + " | ".join(f"{r[c]:.4f}" for c in QUARTILES) + f" | {r['zero_hit']:.1%} |")
    lines.append("| Unreachable test share | " + " | ".join(f"{grp.loc[c, 'unreach']:.1%}" for c in QUARTILES) + " | |")
    lines.append("| Mean mainstreamness | " + " | ".join(f"{grp.loc[c, 'mainstream']:.1f}" for c in QUARTILES) + " | |")
    md = ("# Test NDCG@10 by user mainstreamness quartile (all, seed 0–4 mean)\n\n" + "\n".join(lines)
          + "\n\n- mainstreamness: 사용자의 학습 아티스트 평균 학습 청취자 수, seed마다 4분위\n"
          + "- Unreachable test share: 분위 사용자의 test 아티스트 중 학습 청취자가 없는 비율의 평균\n")
    (out_dir / "error_mainstream.md").write_text(md)
    print(md)
    print(f"saved {out_dir / 'error_mainstream.md'}\nsaved {out_dir / 'error_mainstream.csv'}")


if __name__ == "__main__":
    main()

"""RWR 근거 분석 (seed 하나의 validation) → results/analysis/

(a) restart별 RWR top-10이 3걸음 P3(α 1, 같은 β) top-10, 인기순 top-10과 몇 개 겹치나
    → restart_overlap.csv. 그림 1 입력
(b) 정답(validation 쌍)과 방법별 추천의 인기도 분포, 인기 구간별 맞힌 비율
    → methods_val.csv, bucket_hits.csv. 그림 2 입력(MF·Item-CF·인기순 점)
(c) 실제 사용자 예시: RWR(restart 0.9) β 0과 β 0.375의 top-10 → examples.md
    사용자 선택 규칙(실행 전 고정): ① seed로 무작위 1명 ② β 보정으로 맞힌 수가 가장 많이 는 1명(동률이면 작은 번호)

설정은 README 확정값과 같다. 인기도·head 구분은 학습 데이터만 쓴다.

예)
  python scripts/rwr_analysis.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lastfm_rec.analysis import bucket_hits, mean_overlap, popularity_bucket, top_k  # noqa: E402
from lastfm_rec.data import load_artist_names, load_user_artists, preprocess  # noqa: E402
from lastfm_rec.metrics import evaluate, head_items, item_popularity  # noqa: E402
from lastfm_rec.models import MF, P3, RWR, ItemCF, Popularity  # noqa: E402
from lastfm_rec.split import split_per_user  # noqa: E402

RESTARTS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
BETA = 0.375            # RWR·RP3β 확정 β
EXAMPLE_RESTART = 0.9   # RWR 확정 restart
MF_PARAMS = {"n_factors": 256, "reg": 0.1, "neg_ratio": 12, "lr": 0.01, "epochs": 120}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    k = args.k

    out = ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    enc, _ = preprocess(load_user_artists())
    sp = split_per_user(enc.interactions, seed=args.seed)
    fit_df, eval_df = sp.fit_set("val"), sp.eval_set("val")
    users = np.sort(eval_df["u"].unique())
    n_users, n_items = enc.n_users, enc.n_items
    pop = item_popularity(fit_df, n_items)
    head = head_items(pop)
    bucket = popularity_bucket(pop, head)
    penalty = (pop + 1.0) ** BETA

    def as_dict(arr):
        return {int(u): arr[j] for j, u in enumerate(users)}

    def fit_recommend(model):
        t0 = time.perf_counter()
        model.fit(fit_df, n_users, n_items)
        rec = model.recommend(users, k=k)
        return np.stack([rec[int(u)] for u in users]), time.perf_counter() - t0

    # 기준 목록: 인기순, P3(α 1) β 0 / β 0.375
    top = {}
    secs = {}
    top["인기순"], secs["인기순"] = fit_recommend(Popularity())
    top["P3 α1 β0"], secs["P3 α1 β0"] = fit_recommend(P3(alpha=1.0, beta=0.0))
    top["P3 α1 β0.375"], secs["P3 α1 β0.375"] = fit_recommend(P3(alpha=1.0, beta=BETA))
    print("baselines done", flush=True)

    # (a) restart별 RWR. 전파는 한 번만 하고 β 0 / β 0.375 목록을 같이 만든다
    rows = []
    for c in RESTARTS:
        t0 = time.perf_counter()
        m = RWR(restart=c, beta=0.0, max_iter=200).fit(fit_df, n_users, n_items)
        t0_list, t1_list = [], []
        for s in range(0, len(users), args.batch):
            ub = users[s:s + args.batch]
            sc = m.score(ub)
            seen = m.seen[ub]
            t0_list.append(top_k(sc, seen, k))
            t1_list.append(top_k(sc / penalty, seen, k))
        sec = time.perf_counter() - t0
        for beta, lst in ((0.0, t0_list), (BETA, t1_list)):
            arr = np.vstack(lst)
            summ, _ = evaluate(as_dict(arr), eval_df, fit_df, n_items, k=k)
            p3 = top["P3 α1 β0"] if beta == 0 else top["P3 α1 β0.375"]
            rows.append({"restart": c, "beta": beta,
                         "overlap_p3": mean_overlap(arr, p3), "overlap_popularity": mean_overlap(arr, top["인기순"]),
                         f"ndcg@{k}": summ[f"ndcg@{k}"], f"recall@{k}": summ[f"recall@{k}"],
                         "avg_popularity": summ["avg_popularity"], "tail_ratio": summ["tail_ratio"],
                         "iters_max": max(m.n_iter_), "sec_both_betas": sec})
            if c == EXAMPLE_RESTART:
                name = f"RWR restart {c} β{beta:g}"
                top[name], secs[name] = arr, sec
        print(f"restart {c}: {sec:.1f}s, max iter {max(m.n_iter_)}", flush=True)
        pd.DataFrame(rows).to_csv(out / "restart_overlap.csv", index=False)

    # (b) 나머지 방법과 정답 분포
    top["RP3β α0.75 β0.375"], secs["RP3β α0.75 β0.375"] = fit_recommend(P3(alpha=0.75, beta=BETA))
    top["Item-CF k2000"], secs["Item-CF k2000"] = fit_recommend(ItemCF(n_neighbors=2000))
    print("itemcf done", flush=True)
    top["MF 확정값"], secs["MF 확정값"] = fit_recommend(MF(seed=args.seed, **MF_PARAMS))
    print("mf done", flush=True)

    truth_pop = pop[eval_df["i"].to_numpy()]
    mrows = [{"method": "정답(validation 쌍)", "median_popularity": float(np.median(truth_pop)),
              "avg_popularity": float(truth_pop.mean()), "head_share": float(head[eval_df["i"].to_numpy()].mean())}]
    brows = []
    order = ["인기순", "P3 α1 β0", "P3 α1 β0.375", f"RWR restart {EXAMPLE_RESTART} β0",
             f"RWR restart {EXAMPLE_RESTART} β{BETA:g}", "RP3β α0.75 β0.375", "Item-CF k2000", "MF 확정값"]
    for name in order:
        arr = top[name]
        summ, _ = evaluate(as_dict(arr), eval_df, fit_df, n_items, k=k)
        items = arr.ravel()
        mrows.append({"method": name, "median_popularity": float(np.median(pop[items])),
                      "avg_popularity": summ["avg_popularity"], "head_share": float(head[items].mean()),
                      f"recall@{k}": summ[f"recall@{k}"], f"ndcg@{k}": summ[f"ndcg@{k}"],
                      "coverage": summ["coverage"], "tail_ratio": summ["tail_ratio"], "sec": secs[name]})
        bh = bucket_hits(as_dict(arr), eval_df, bucket)
        bh.insert(0, "method", name)
        brows.append(bh.rename_axis("bucket").reset_index())
    pd.DataFrame(mrows).to_csv(out / "methods_val.csv", index=False)
    pd.concat(brows).to_csv(out / "bucket_hits.csv", index=False)

    # (c) 사용자 예시
    names = load_artist_names()
    truth = eval_df.groupby("u")["i"].apply(set).to_dict()
    a = top[f"RWR restart {EXAMPLE_RESTART} β0"]
    b = top[f"RWR restart {EXAMPLE_RESTART} β{BETA:g}"]
    hits_a = np.array([len(set(x) & truth[int(u)]) for x, u in zip(a, users)])
    hits_b = np.array([len(set(x) & truth[int(u)]) for x, u in zip(b, users)])
    rng = np.random.default_rng(args.seed)
    picks = [("무작위 추출", int(rng.integers(len(users)))),
             ("β 보정으로 맞힌 수가 가장 많이 는 사용자(최대 효과 사례)", int(np.argmax(hits_b - hits_a)))]
    lines = [f"# RWR(restart {EXAMPLE_RESTART}) β 0 vs β {BETA:g} top-{k} 예시 (seed {args.seed} validation)", "",
             "청취자 수 = 학습 데이터에서 그 아티스트를 들은 사용자 수, ✓ = validation에 숨겨 둔 정답", ""]
    for label, j in picks:
        u = int(users[j])
        n_train = int((fit_df["u"] == u).sum())
        lines += [f"## {label}: 사용자 {enc.user_ids[u]} (학습 {n_train}개, 정답 {len(truth[u])}개, "
                  f"맞힌 수 {hits_a[j]} → {hits_b[j]})", "",
                  f"| 순위 | β 0 | 청취자 | | β {BETA:g} | 청취자 | |", "|--|--|--|--|--|--|--|"]
        for r in range(k):
            ia, ib = int(a[j, r]), int(b[j, r])
            lines.append(f"| {r + 1} | {names.get(enc.item_ids[ia], ia)} | {pop[ia]} | {'✓' if ia in truth[u] else ''} "
                         f"| {names.get(enc.item_ids[ib], ib)} | {pop[ib]} | {'✓' if ib in truth[u] else ''} |")
        lines.append("")
    lines.append(f"맞힌 수 변화(전체 {len(users)}명): 늘어남 {(hits_b > hits_a).sum()}명, "
                 f"같음 {(hits_b == hits_a).sum()}명, 줄어듦 {(hits_b < hits_a).sum()}명")
    (out / "examples.md").write_text("\n".join(lines), encoding="utf-8")

    json.dump({"seed": args.seed, "k": k, "beta": BETA, "n_eval_users": int(len(users)),
               "head_items": int(head.sum()), "head_min_listeners": int(pop[head].min())},
              open(out / "meta.json", "w"), ensure_ascii=False, indent=1)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(mrows).round(4).to_string(index=False))
    print(pd.concat(brows).to_string(index=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()

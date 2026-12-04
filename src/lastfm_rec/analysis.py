"""RWR 근거 분석용 함수: 점수 → top-k, 추천 목록 겹침, 인기 구간별 정답·적중.

인기도와 구간은 학습 데이터(fit_df)의 청취자 수로만 정한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

BUCKETS = ["head", "10명 이상", "1~9명", "0명"]


def top_k(scores: np.ndarray, seen_rows: sp.csr_matrix, k: int = 10) -> np.ndarray:
    """(사용자 수, 아티스트 수) 점수에서 이미 들은 아티스트를 뺀 상위 k개. Recommender.recommend와 같은 규칙."""
    sc = np.array(scores, dtype=float, copy=True)
    sc[seen_rows.nonzero()] = -np.inf
    top = np.argpartition(-sc, kth=min(k, sc.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(sc, top, axis=1).argsort(axis=1, kind="stable")[:, ::-1]
    return np.take_along_axis(top, order, axis=1)


def mean_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """사용자별 top-k 두 목록에서 겹치는 아티스트 비율(|A ∩ B| / k)의 평균. 순서는 보지 않는다."""
    k = a.shape[1]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def popularity_bucket(pop: np.ndarray, head: np.ndarray) -> np.ndarray:
    """아티스트별 구간 이름. head = metrics.head_items 마스크, 나머지는 학습 청취자 수로 나눈다."""
    out = np.where(pop >= 10, BUCKETS[1], np.where(pop >= 1, BUCKETS[2], BUCKETS[3])).astype(object)
    out[head] = BUCKETS[0]
    return out


def bucket_hits(recs: dict[int, np.ndarray], eval_df: pd.DataFrame, bucket: np.ndarray) -> pd.DataFrame:
    """구간별 정답 쌍 수, 맞힌 쌍 수, 맞힌 비율(맞힌 수 / 정답 수)."""
    truth = set(zip(eval_df["u"].to_numpy(), eval_df["i"].to_numpy()))
    hit_pairs = [(u, i) for u, items in recs.items() for i in items if (u, int(i)) in truth]
    n_truth = pd.Series(bucket[eval_df["i"].to_numpy()]).value_counts()
    n_hit = pd.Series([bucket[i] for _, i in hit_pairs], dtype=object).value_counts()
    df = pd.DataFrame({"정답 수": n_truth, "맞힌 수": n_hit}).reindex(BUCKETS).fillna(0).astype(int)
    df["맞힌 비율"] = (df["맞힌 수"] / df["정답 수"].replace(0, np.nan)).round(4)
    return df

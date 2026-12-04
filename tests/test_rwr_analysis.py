import numpy as np
import pandas as pd
import scipy.sparse as sp

from lastfm_rec.analysis import bucket_hits, mean_overlap, popularity_bucket, top_k


def test_top_k_skips_seen_and_orders():
    sc = np.array([[0.9, 0.1, 0.5, 0.7], [0.2, 0.8, 0.6, 0.4]])
    seen = sp.csr_matrix(np.array([[1, 0, 0, 0], [0, 0, 1, 0]]))
    assert top_k(sc, seen, k=2).tolist() == [[3, 2], [1, 3]]


def test_mean_overlap_hand_count():
    a = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    b = np.array([[4, 3, 9, 9], [5, 6, 7, 8]])  # 2/4, 4/4
    assert mean_overlap(a, b) == (0.5 + 1.0) / 2


def test_bucket_hits_counts():
    pop = np.array([100, 50, 12, 3, 0])
    head = np.array([True, False, False, False, False])
    bucket = popularity_bucket(pop, head)
    assert bucket.tolist() == ["head", "10명 이상", "10명 이상", "1~9명", "0명"]
    eval_df = pd.DataFrame({"u": [0, 0, 1, 1], "i": [0, 3, 2, 4]})
    recs = {0: np.array([0, 1]), 1: np.array([3, 1])}  # 사용자 0이 아티스트 0(head)만 맞힘
    df = bucket_hits(recs, eval_df, bucket)
    assert df.loc["head"].tolist() == [1, 1, 1.0]
    assert df.loc["1~9명", "정답 수"] == 1 and df.loc["1~9명", "맞힌 수"] == 0
    assert df.loc["0명", "정답 수"] == 1

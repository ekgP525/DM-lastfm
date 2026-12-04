# Last.fm 음악 추천 — 랜덤워크 추천의 인기 편향 측정과 보정

SCE331 Data Mining (2026-2) Group 10

## Overview

- HetRec 2011 Last.fm 2K 청취 기록으로 사용자별 Top-10 아티스트 추천
- 행렬 기반(Item-based CF, MF)과 그래프 기반(RWR) 추천을 같은 split·같은 지표로 비교
- 주 질문: RWR이 인기 아티스트로 더 쏠리는가(H1), 인기도 보정 RWR이 정확도를 크게 잃지 않고 롱테일을 늘리는가(H2), MinHash-LSH 근사 이웃이 Item-CF의 정확도를 유지하는가(H3)

## Team

| 이름 | 학번 | 담당 |
| --- | --- | --- |
| 박채연 | 202422136 | Item-CF + MinHash-LSH |
| 진주영 | 202422090 | MF (negative sampling) |
| 이다혜 | 202422051 | RWR + 인기도 보정 β + G1~G3 |

## Repository layout

```
scripts/
  download_data.py     데이터 다운로드, 압축 해제, 접근일·sha256 기록
  data_stats.py        보고서 데이터 장용 통계 → results/data_stats.json
  eda_figures.py       데이터 장 EDA 그림·수치 → results/figures/fig_data.{pdf,png}, results/eda_stats.json
  run_experiment.py    방법 × seed 실행 → results/metrics_*.json, per_user_*.csv
  tune.py              seed 0 validation 그리드 탐색 → results/tune_*.csv
  make_tables.py       방법 간 비교 표(평균 ± 표준편차) → results/tables/compare_{val,test}.{md,csv}
  bootstrap_table.py   방법 간 차이의 seed별 paired bootstrap 95% CI → results/tables/bootstrap_*.{md,csv}
  run_test_all.sh      최종 test 일괄 실행(확정값 × seed 0–4) + 비교·bootstrap 표, 실행 환경 → results/test_env.txt
  lsh_sweep.py         H3: MinHash-LSH (b, r) 탐색, 이웃 recall·후보 쌍 수·Recall@10 → results/lsh_sweep.csv
  fig_lsh.py           그림 3(H3) → results/figures/fig3_lsh.{pdf,png}
src/lastfm_rec/
  data.py              로딩, log(1+plays), 사용자 필터, ID 인코딩, 친구·태그 인코딩
  split.py             사용자별 train/val/test 분할(seed 고정)
  graph.py             학습 데이터만으로 RWR 그래프 구성(G1/G2/G3), 전이 행렬
  metrics.py           Recall@K, NDCG@K, coverage, 평균 인기도, tail 비율, paired bootstrap
  tables.py            비교 표, 실행 조건(K, seed, 평가 사용자 수) 확인, bootstrap 쌍 비교·판정
  models/
    base.py            Recommender 인터페이스(fit, score, recommend)
    baselines.py       인기도 순, 무작위
    stubs.py           ItemCF, MinHashLSH, RWR, MF, P3(P3α / RP3β baseline)
tests/                 분할·leakage·지표 단위 테스트
data/raw/              원본 데이터(커밋하지 않음)
results/               실행 결과(커밋하지 않음)
notebooks/             EDA, 그림, colab_run.ipynb(Colab 실행용)
```

## Environment / setup

```bash
# Python 3.13 (.python-version). uv가 있으면: uv venv --python 3.13 .venv
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

- requirements.txt는 버전을 고정함(Python 3.13.15, numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, matplotlib 3.11.2). 모든 팀원이 같은 버전으로 실행
- macOS 기본 Python 3.9(numpy 2.0.x)에서는 행렬곱에 근거 없는 RuntimeWarning이 나옴 → 3.13 사용
- 로컬 설정이 어려우면 Colab: `notebooks/colab_run.ipynb` (레포 클론 → 고정 버전 설치 → 데이터 다운로드 → 스크립트 실행)
- 최종 `--stage test`는 한 기계에서 일괄 실행(계획서 기준 B)
- 최종 실험 환경(CPU, 메모리)은 results/metrics_*.json의 env 필드와 함께 여기에 기록

## Data sources and acquisition

- HetRec 2011 Last.fm 2K, GroupLens 배포 [1]
- 비상업적 용도 한정. 원본은 repo에 포함하지 않음

```bash
python scripts/download_data.py   # data/raw/hetrec2011-lastfm-2k/, data/raw/ACCESS_DATE.txt
```

## Preprocessing

- 청취 횟수 → log(1 + plays)
- 아티스트 5명 미만 사용자 제외
- 태그: 연도 2005~2011 범위 밖 행 제거, 평가 쌍(같은 사용자–같은 아티스트)에 달린 태그는 그래프에서 제외
- 필터 전후 규모: `python scripts/data_stats.py`
- EDA 그림(롱테일, 사용자당 아티스트 수, 청취 횟수, 친구 수): `python scripts/eda_figures.py`
- 사용자당 아티스트 수 상한이 50(사용자 97%가 정확히 50) → 사용자별 상위 50명만 남긴 절단 데이터로 보고 한계에 기재

## Algorithms

| 알고리즘 | 강의 | 역할 |
| --- | --- | --- |
| Item-based CF | DM_09 Recom1 | 아티스트 코사인 유사도 이웃 가중합 |
| Regularized MF (bias, negative sampling) | DM_10 Recom2 | 잠재 요인 내적 + bias |
| Random Walk with Restart | DM_11 Link Analysis | 사용자 seed 이분 그래프 근접도 |
| MinHash + LSH | DM_04 LSH | Item-CF 이웃 후보 근사 |

- RWR은 teleport 집합이 사용자 한 명인 Personalized PageRank와 같은 식
- 인기도 보정(점수 ÷ (학습 청취자 수 + 1)^β)과 그래프 변형 G1~G3는 RWR의 변형·ablation이며 별도 알고리즘이 아님
- Baseline: 인기도 순, 무작위, P3α / RP3β [2][3]
- P3α / RP3β: 같은 이분 그래프에서 사용자 → 아티스트 → 사용자 → 아티스트 3걸음 전이확률로 점수. 전이확률은 (w / 합)^α, RP3β는 점수를 (학습 청취자 수 + 1)^β로 나눔(RWR 보정과 같은 방식). [2] 2.2절 정의를 따르고, 원 구현의 아이템 이웃 top-K 자르기는 하지 않음. 인기도 보정 RWR과 비교하는 강한 baseline이며 별도 알고리즘으로 세지 않음
- MinHash-LSH는 아티스트의 학습 청취자 집합(Jaccard)으로 후보 쌍만 고르고, 이웃 유사도는 Item-CF와 같은 log 가중 코사인을 후보 쌍에서만 계산. 학습 청취자가 없는 아티스트는 후보에서 제외

## Experiment commands / configurations

```bash
# 하이퍼파라미터 선택: train으로 학습, validation으로 평가
python scripts/run_experiment.py --method popularity --stage val
python scripts/run_experiment.py --method rwr --stage val --params '{"restart": 0.3, "beta": 0.0}' --tag _c03
python scripts/tune.py --method mf --grid '{"n_factors": [16, 32, 64], "reg": [0.01, 0.05]}'

# 최종 평가: train+val로 학습, test로 평가 (확정한 값으로 한 번)
bash scripts/run_test_all.sh   # 아래 확정값으로 모든 방법을 한 환경에서 실행. 끊기면 다시 실행해 이어서 진행
python scripts/run_experiment.py --method rwr --stage test --params '{"restart": 0.3, "beta": 0.5}'
```

- seed: 0, 1, 2, 3, 4 (분할과 모델 난수 모두)
- 분할: 사용자별 test 20%, 나머지 중 validation 10%

### 확정 하이퍼파라미터

seed 0 validation NDCG@10(all) 최대 기준으로 고르고 나머지 seed에 고정.

| 방법 | 값 | 탐색 범위와 근거 |
| --- | --- | --- |
| MF | `{"n_factors": 256, "reg": 0.1, "neg_ratio": 12, "lr": 0.01, "epochs": 120}` | 1차(epochs 30): n_factors {16, 32, 64, 128} × reg {0.01, 0.05, 0.1} × neg_ratio {1, 3, 5} × lr {0.005, 0.01, 0.02}. 최적이 범위 끝이라 2차(lr 0.01): n_factors {128, 256} × reg {0.1, 0.2, 0.4} × neg_ratio {5, 8, 12}. epochs {20, 30, 50, 80, 120, 200}, epochs 120에서 reg {0.05, 0.1, 0.2} 재확인. 상위 조합 간 NDCG 차이(≤0.003)는 seed 하나의 변동 폭 수준 |
| Item-CF | `{"n_neighbors": 2000}` | 1차: n_neighbors {5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000}. 최적이 범위 끝이라 2차: {1000, 1500, 2000, 3000, 5000, 10000, 20000}. k ≥ 5000은 결과가 같음(유사도가 0이 아닌 이웃이 5000개 미만이라 자르지 않음). k=2000과 전체 사용의 차이 0.0003, seed 간 표준편차 0.0022 수준. k가 커질수록 coverage가 줄고 평균 인기도가 오름 |
| Item-CF + MinHash-LSH (`itemcf_lsh`) | `{"n_neighbors": 2000, "b": 200, "r": 1}` | n_neighbors는 Item-CF 확정값. b {10, 20, 50, 100, 200} × r {1, 2, 3, 5}, seed 0 validation. 선택 기준(실험 전 고정): 정확한 top-2000 이웃 recall ≥ 0.9 중 후보 쌍 최소 → (200, 1), 이웃 recall 0.940, 후보 711,115쌍(공통 청취자가 있는 쌍의 93.6%). LSH 해시 seed = 분할 seed |
| RWR, 보정 없음 (`rwr_beta0_final`) | `{"restart": 0.9, "beta": 0.0, "max_iter": 200}` | restart {0.1, …, 0.9} × β {0, 0.25, 0.375, 0.5, 0.75, 1.0} (restart 0.1~0.5는 β 1.0 포함, 0.6~0.9는 β 0~0.75). β 0 중 NDCG 최대. H1(보정 전 쏠림) 측정용 |
| RWR + 인기도 보정 (`rwr_final`) | `{"restart": 0.9, "beta": 0.375, "max_iter": 200}` | 같은 그리드에서 NDCG 최대(0.1468). restart 0.6~0.9의 NDCG 차이 ≤ 0.001로 seed 하나의 변동 폭 수준. restart → 1이면 결과가 3걸음(P3)으로 수렴해 0.9 위로는 넓히지 않음. β ≥ 0.75에서 정확도 급락 |
| P3α (`p3_beta0_final`) | `{"alpha": 1.25, "beta": 0.0}` | α {0.5, 0.75, 1.0, 1.25} × β {0, 0.25, 0.375, 0.5, 0.75}. β 0 중 NDCG 최대 |
| RP3β (`p3_final`) | `{"alpha": 0.75, "beta": 0.375}` | 같은 그리드에서 NDCG 최대(0.1476). α 1.0, β 0.25~0.375와 차이 ≤ 0.002 |

```bash
python scripts/tune.py --method mf --tag _grid1 --grid '{"n_factors": [16, 32, 64, 128], "reg": [0.01, 0.05, 0.1], "neg_ratio": [1, 3, 5], "lr": [0.005, 0.01, 0.02]}'
python scripts/tune.py --method mf --tag _grid2 --fixed '{"lr": 0.01}' --grid '{"n_factors": [128, 256], "reg": [0.1, 0.2, 0.4], "neg_ratio": [5, 8, 12]}'
python scripts/tune.py --method mf --tag _epochs --fixed '{"lr": 0.01, "n_factors": 256, "reg": 0.1, "neg_ratio": 12}' --grid '{"epochs": [20, 30, 50, 80, 120, 200]}'
python scripts/tune.py --method mf --tag _reg_e120 --fixed '{"lr": 0.01, "n_factors": 256, "neg_ratio": 12, "epochs": 120}' --grid '{"reg": [0.05, 0.1, 0.2]}'
python scripts/run_experiment.py --method mf --stage val --params '{"n_factors": 256, "reg": 0.1, "neg_ratio": 12, "lr": 0.01, "epochs": 120}' --tag _final
python scripts/tune.py --method itemcf --tag _k1 --grid '{"n_neighbors": [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000]}'
python scripts/tune.py --method itemcf --tag _k2 --grid '{"n_neighbors": [1000, 1500, 2000, 3000, 5000, 10000, 20000]}'
python scripts/run_experiment.py --method itemcf --stage val --params '{"n_neighbors": 2000}' --tag _final
python scripts/lsh_sweep.py --fixed '{"n_neighbors": 2000}' --b 10,20,50,100,200 --r 1,2,3,5
python scripts/run_experiment.py --method itemcf_lsh --stage val --params '{"n_neighbors": 2000, "b": 200, "r": 1}' --tag _final
python scripts/tune.py --method rwr --fixed '{"max_iter": 200}' --grid '{"restart": [0.1, 0.2, 0.3, 0.4, 0.5], "beta": [0.0, 0.25, 0.5, 0.75, 1.0]}'
python scripts/tune.py --method rwr --tag _ext --fixed '{"max_iter": 200}' --grid '{"restart": [0.6, 0.7, 0.8, 0.9], "beta": [0.0, 0.25, 0.375, 0.5, 0.75]}'
python scripts/tune.py --method rwr --tag _b375 --fixed '{"max_iter": 200}' --grid '{"restart": [0.1, 0.2, 0.3, 0.4, 0.5], "beta": [0.375]}'
python scripts/tune.py --method p3 --grid '{"alpha": [0.5, 0.75, 1.0, 1.25], "beta": [0.0, 0.25, 0.375, 0.5, 0.75]}'
python scripts/run_experiment.py --method rwr --stage val --params '{"restart": 0.9, "beta": 0.0, "max_iter": 200}' --tag _beta0_final
python scripts/run_experiment.py --method rwr --stage val --params '{"restart": 0.9, "beta": 0.375, "max_iter": 200}' --tag _final
python scripts/run_experiment.py --method p3 --stage val --params '{"alpha": 1.25, "beta": 0.0}' --tag _beta0_final
python scripts/run_experiment.py --method p3 --stage val --params '{"alpha": 0.75, "beta": 0.375}' --tag _final
```

## Evaluation

- Recall@10, NDCG@10: 사용자 평균, seed 5개 평균 ± 표준편차
- 평가 범위 2종: 전체 평가 쌍(all), 학습 청취자 1명 이상인 아티스트만(reachable)
- Coverage, 평균 인기도(학습 청취자 수), tail 비율(head = 학습 청취 건수 누적 20% 상위 아티스트)
- 방법 간 차이: 사용자 단위 paired bootstrap 95% 신뢰구간 (`metrics.paired_bootstrap`, per_user_*.csv 입력)

## Reproducing tables / figures

```bash
# 방법 간 비교 표: 이름=결과 파일 이름(metrics_<이름>_<stage>.json). 없는 파일은 건너뜀
python scripts/make_tables.py --stage val --runs Random=random Popularity=popularity MF=mf_final ItemCF=itemcf_final RWR_beta0=rwr_beta0_final RWR=rwr_final P3alpha=p3_beta0_final RP3beta=p3_final

# 방법 간 차이: seed마다 사용자 단위 paired bootstrap 95% CI. 모든 seed가 같은 방향일 때만 차이로 판정
python scripts/bootstrap_table.py --stage test --runs Popularity=popularity MF=mf_final ItemCF=itemcf_final RWR_beta0=rwr_beta0_final RWR=rwr_final RP3beta=p3_final --pairs RWR_beta0:MF RWR_beta0:ItemCF RWR:RWR_beta0 RWR:RP3beta

# 그림 3 (H3): lsh_sweep.py 결과 CSV로 그림
python scripts/fig_lsh.py
```

- 비교 쌍: `RWR_beta0:MF`·`RWR_beta0:ItemCF` = H1(보정 전 RWR이 더 쏠리나), `RWR:RWR_beta0` = H2(보정 효과), `RWR:RP3beta` = 같은 보정을 쓰는 3걸음 baseline 대비

- 그림 생성 순서는 구현 완료 후 기재

## References and external code

[1] I. Cantador, P. Brusilovsky, and T. Kuflik, "2nd Workshop on Information Heterogeneity and Fusion in Recommender Systems (HetRec 2011)," in *Proc. 5th ACM Conf. Recommender Systems (RecSys 2011)*, 2011. Dataset: https://grouplens.org/datasets/hetrec-2011/

[2] M. Ferrari Dacrema, P. Cremonesi, and D. Jannach, "Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches," in *Proc. 13th ACM Conf. Recommender Systems (RecSys 2019)*, 2019. doi:10.1145/3298689.3347058

[3] F. Christoffel, B. Paudel, C. Newell, and A. Bernstein, "Blockbusters and Wallflowers: Accurate, Diverse, and Scalable Recommendations with Random Walks," in *Proc. 9th ACM Conf. Recommender Systems (RecSys 2015)*, 2015. doi:10.1145/2792838.2800180

- 외부 code 재사용 시 원본 링크와 license를 여기에 기재

## AI-use statement

- 2026-11-13, Anthropic Claude(Claude Opus 5.5)로 repo 초기 구조와 공통 코드(data.py, split.py, graph.py, metrics.py, models/base.py, models/baselines.py, scripts/, tests/)의 초안을 작성함
- 단위 테스트(합성 데이터)로 동작을 확인함. 실제 데이터 실행 결과 검증과 이후 수정 내역은 팀이 추가 기재

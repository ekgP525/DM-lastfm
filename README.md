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
| 진주영 | 202422090 | RWR + 인기도 보정 β, P3α / RP3β baseline |
| 이다혜 | 202422051 | MF (negative sampling), 데이터 통계·EDA, 비교·bootstrap 표, 최종 test 실행 |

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
  rwr_analysis.py      H1·H2 근거 분석: restart별 top-10 겹침, 방법별 인기도 분포, 사용자 예시 → results/analysis/
  fig_rwr.py           H1·H2 그림 → results/figures/fig1_rwr_restart.{pdf,png}, fig2_beta_tradeoff.{pdf,png}
  error_analysis.py    사용자 주류 성향 4분위별 test NDCG@10 → results/tables/error_mainstream.{md,csv}
src/lastfm_rec/
  data.py              로딩, log(1+plays), 사용자 필터, ID 인코딩, 친구·태그 인코딩
  split.py             사용자별 train/val/test 분할(seed 고정)
  graph.py             학습 데이터만으로 RWR 그래프 구성(G1/G2/G3), 전이 행렬
  metrics.py           Recall@K, NDCG@K, coverage, 평균 인기도, tail 비율, paired bootstrap
  tables.py            비교 표, 실행 조건(K, seed, 평가 사용자 수) 확인, bootstrap 쌍 비교·판정
  analysis.py          RWR 분석용 top-k, 추천 목록 겹침, 인기 구간별 정답·적중
  models/
    base.py            Recommender 인터페이스(fit, score, recommend)
    baselines.py       인기도 순, 무작위
    stubs.py           ItemCF, MinHashLSH, RWR, MF, P3(P3α / RP3β baseline)
tests/                 분할·leakage·지표 단위 테스트
data/raw/              원본 데이터(커밋하지 않음)
results/               실행 결과(커밋하지 않음)
notebooks/             colab_run.ipynb(Colab 실행용, 최종 test 일괄 실행 포함)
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
- 최종 `--stage test`는 실행 시간 비교를 위해 한 환경에서 `scripts/run_test_all.sh`로 일괄 실행함: Google Colab CPU 런타임(AMD EPYC 7B12 8 vCPU, 메모리 53 GB, Linux x86_64), Python 3.13.18, 패키지는 requirements.txt와 같은 버전, commit 052b621, 전체 약 1시간 17분, GPU 미사용. 실행 환경은 results/test_env.txt에 자동 기록됨
- 하이퍼파라미터 탐색(validation)은 팀원별 환경에서 같은 고정 버전으로 실행함

## Data sources and acquisition

- HetRec 2011 Last.fm 2K, GroupLens 배포 [1]: https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip
- 접근일 2026-11-20, zip sha256 `6738f48195667ff03caaab4d32ca9a3133d8cc026b7c3cdaf6ce1010e913c59c` (download_data.py가 ACCESS_DATE.txt에 기록)
- 규모: 사용자 1,892명, 아티스트 17,632명, 사용자–아티스트 청취 92,834건, 친구 관계 12,717쌍, 태그 부여 186,479건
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
- 인기도 보정(점수 ÷ (학습 청취자 수 + 1)^β)은 RWR의 변형이며 별도 알고리즘이 아님
- 실험한 그래프는 G1(사용자–아티스트)뿐임. 친구(G2)·태그(G3) 간선을 더하는 구성은 graph.py에 구현했으나 RWR 실행에 연결하지 않아 평가하지 않음(보고서 한계에 기재)
- Baseline: 인기도 순, 무작위, P3α / RP3β [2][3]
- P3α / RP3β: 같은 이분 그래프에서 사용자 → 아티스트 → 사용자 → 아티스트 3걸음 전이확률로 점수. 전이확률은 (w / 합)^α, RP3β는 점수를 (학습 청취자 수 + 1)^β로 나눔(RWR 보정과 같은 방식). [2] 2.2절 정의를 따르고, 원 구현의 아이템 이웃 top-K 자르기는 하지 않음. 인기도 보정 RWR과 비교하는 강한 baseline이며 별도 알고리즘으로 세지 않음
- MinHash-LSH는 아티스트의 학습 청취자 집합(Jaccard)으로 후보 쌍만 고르고, 이웃 유사도는 Item-CF와 같은 log 가중 코사인을 후보 쌍에서만 계산. 학습 청취자가 없는 아티스트는 후보에서 제외

## Experiment commands / configurations

```bash
# 하이퍼파라미터 선택: train으로 학습, validation으로 평가 (방법별 탐색 명령은 아래 "확정 하이퍼파라미터")
python scripts/run_experiment.py --method popularity --stage val
python scripts/run_experiment.py --method random --stage val

# 최종 평가: train+val로 학습, test로 평가. 아래 확정값으로 모든 방법 × seed 0–4를 한 환경에서 실행하고
# 비교 표·bootstrap 표까지 만듦. 끊기면 다시 실행해 이어서 진행
bash scripts/run_test_all.sh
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

## Results (test, seed 0–4 평균, all)

| 방법 | Recall@10 | NDCG@10 | Coverage | Tail ratio | 평균 인기도 |
| --- | --- | --- | --- | --- | --- |
| Random | 0.0006 | 0.0006 | 0.654 | 0.996 | 4.0 |
| Popularity | 0.0695 | 0.0790 | 0.002 | 0.000 | 352.9 |
| MF | **0.1922** | **0.2333** | 0.053 | 0.332 | 192.7 |
| Item-CF | 0.1765 | 0.2164 | 0.158 | 0.441 | 155.5 |
| Item-CF + LSH | 0.1766 | 0.2162 | 0.158 | 0.437 | 157.3 |
| RWR (β 0) | 0.1606 | 0.1940 | 0.041 | 0.157 | 236.9 |
| RWR (β 0.375) | 0.1837 | 0.2235 | 0.159 | 0.445 | 158.1 |
| P3α | 0.1672 | 0.2018 | 0.054 | 0.210 | 222.9 |
| RP3β | 0.1820 | 0.2207 | 0.107 | 0.348 | 182.7 |

- 정확도의 seed 간 표준편차 ≤ 0.003. 표준편차·reachable 범위·실행 시간은 `results/tables/compare_test.md`
- bootstrap: RWR(β 0) < MF, RWR(β 0) < Item-CF, RWR > RWR(β 0), MF > Popularity (5개 seed 모두), Item-CF + LSH와 Item-CF는 차이 없음, RWR과 RP3β는 혼재

## Reproducing tables / figures

```bash
# 방법 간 비교 표(test)와 bootstrap 표(all, reachable): run_test_all.sh 마지막 단계에서 자동 생성
#   → results/tables/compare_test.md, bootstrap_test_{all,reachable}.md
# validation 비교 표: 이름=결과 파일 이름(metrics_<이름>_<stage>.json). 없는 파일은 건너뜀
python scripts/make_tables.py --stage val --runs Random=random Popularity=popularity MF=mf_final ItemCF=itemcf_final RWR_beta0=rwr_beta0_final RWR=rwr_final P3alpha=p3_beta0_final RP3beta=p3_final

# 방법 간 차이를 따로 계산할 때: seed마다 사용자 단위 paired bootstrap 95% CI. 모든 seed가 같은 방향일 때만 차이로 판정
python scripts/bootstrap_table.py --stage test --scope all --runs Popularity=popularity MF=mf_final ItemCF=itemcf_final ItemCF_LSH=itemcf_lsh_final RWR_beta0=rwr_beta0_final RWR=rwr_final RP3beta=p3_final --pairs RWR_beta0:MF RWR_beta0:ItemCF RWR:RWR_beta0 RWR:RP3beta ItemCF_LSH:ItemCF MF:Popularity

# 데이터 그림: EDA
python scripts/eda_figures.py

# H1·H2 그림: 위 "확정 하이퍼파라미터"의 RWR·P3 tune.py 명령(tune_rwr.csv, tune_rwr_ext.csv, tune_rwr_b375.csv, tune_p3.csv)을 먼저 실행
python scripts/rwr_analysis.py   # → results/analysis/restart_overlap.csv, methods_val.csv, bucket_hits.csv, examples.md
python scripts/fig_rwr.py        # → results/figures/fig1_rwr_restart.*, fig2_beta_tradeoff.*

# H3 그림: lsh_sweep.py 결과 CSV로 그림
python scripts/lsh_sweep.py --fixed '{"n_neighbors": 2000}' --b 10,20,50,100,200 --r 1,2,3,5
python scripts/fig_lsh.py

# Error analysis: 사용자 주류 성향 4분위별 test NDCG@10. run_test_all.sh의 per_user_*_test_*.csv 필요
python scripts/error_analysis.py
```

- 비교 쌍: `RWR_beta0:MF`·`RWR_beta0:ItemCF` = H1(보정 전 RWR이 더 쏠리나), `RWR:RWR_beta0` = H2(보정 효과), `RWR:RP3beta` = 같은 보정을 쓰는 3걸음 baseline 대비

- 생성 순서: `download_data.py` → validation 탐색(`tune.py`, `lsh_sweep.py`) → `run_test_all.sh`(test 비교·bootstrap 표) → `eda_figures.py` → `rwr_analysis.py` → `fig_rwr.py` → `fig_lsh.py` → `error_analysis.py`

## References and external code

[1] I. Cantador, P. Brusilovsky, and T. Kuflik, "2nd Workshop on Information Heterogeneity and Fusion in Recommender Systems (HetRec 2011)," in *Proc. 5th ACM Conf. Recommender Systems (RecSys 2011)*, 2011. Dataset: https://grouplens.org/datasets/hetrec-2011/

[2] M. Ferrari Dacrema, P. Cremonesi, and D. Jannach, "Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches," in *Proc. 13th ACM Conf. Recommender Systems (RecSys 2019)*, 2019. doi:10.1145/3298689.3347058

[3] F. Christoffel, B. Paudel, C. Newell, and A. Bernstein, "Blockbusters and Wallflowers: Accurate, Diverse, and Scalable Recommendations with Random Walks," in *Proc. 9th ACM Conf. Recommender Systems (RecSys 2015)*, 2015. doi:10.1145/2792838.2800180

- 외부 code: 재사용하거나 수정해 쓴 외부 코드 없음. 데이터 처리, 네 알고리즘, baseline, 평가 코드는 모두 팀이 작성함(초기 공통 코드 초안의 AI 사용은 아래 AI-use statement)
- 사용 라이브러리(버전은 requirements.txt): numpy, scipy, pandas (BSD-3-Clause), matplotlib (Matplotlib License), pytest (MIT)

## AI-use statement

본 팀은 Anthropic Claude(Claude Opus 5.5)를 다음 작업에 사용함.

- 2026-11-13: 저장소 초기 구조와 공통 코드 초안(data, split, graph, metrics, baselines, scripts, tests). 합성 데이터 단위 테스트와 실제 데이터 실행 결과로 확인
- 2026-11-20 – 12-02 (Claude Code): EDA·데이터 통계 스크립트, MF 구현·탐색, 비교 표·bootstrap 표·test 일괄 실행 스크립트. 단위 테스트(MF negative sampling, 비교 표, bootstrap 판정), 결과 파일과의 수치 대조, 재실행으로 검증
- 2026-11-25 – 11-28: Item-CF k 탐색 범위 설정·결과 해석, MinHash-LSH 구현·(b, r) 탐색·그림 3 스크립트·단위 테스트 초안. 참고 구현과의 결과 일치, Jaccard 추정 오차와 banding 확률의 이론값 비교, 전체 단위 테스트 통과, 실제 데이터 실행으로 검증
- 2026-11-23 – 12-04: RWR·인기도 보정·P3α / RP3β 구현과 탐색, RWR 분석·그림 스크립트(rwr_analysis.py, fig_rwr.py, analysis.py)와 단위 테스트 초안. 작은 그래프의 닫힌 해·손계산 결과와의 일치, 전체 단위 테스트 통과, 실제 데이터 실행으로 검증
- 2026-12-04 – 12-05 (Claude Code): error analysis 스크립트(error_analysis.py), README 정리. 모든 수치를 결과 파일과 대조하고 팀원이 담당 절을 검토

#!/usr/bin/env bash
# 최종 test 일괄 실행: README "확정 하이퍼파라미터"의 값으로 모든 방법 × seed 0–4를 한 환경에서 돌리고
# 비교 표와 bootstrap 표를 만든다. 계획서 기준 B가 한 번 실행한다.
#
#   bash scripts/run_test_all.sh            # 실행
#   DRY_RUN=1 bash scripts/run_test_all.sh  # 명령만 출력
#   PY=.venv/bin/python bash scripts/run_test_all.sh
#
# 이미 results/metrics_<이름>_test.json이 있는 실행은 건너뛴다(세션이 끊겨도 다시 실행하면 이어서 진행).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export PYTHONUNBUFFERED=1  # 진행 로그가 바로 보이도록
mkdir -p results

run() {  # run <결과 이름> <method> <params JSON> <tag>
  local stem="$1" method="$2" params="$3" tag="$4"
  if [[ -f "results/metrics_${stem}_test.json" ]]; then
    echo "[skip] ${stem}: results/metrics_${stem}_test.json 있음"
    return
  fi
  local cmd=("$PY" scripts/run_experiment.py --method "$method" --stage test --params "$params")
  [[ -n "$tag" ]] && cmd+=(--tag "$tag")
  echo "[$(date '+%H:%M:%S')] ${stem}: ${cmd[*]}"
  [[ -n "${DRY_RUN:-}" ]] || "${cmd[@]}"
}

# 실행 환경 기록(보고서 4장)
if [[ -z "${DRY_RUN:-}" ]]; then
  {
    echo "date: $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    "$PY" -c "import platform, numpy, scipy, pandas; print('python:', platform.python_version()); print('numpy:', numpy.__version__, 'scipy:', scipy.__version__, 'pandas:', pandas.__version__); print('platform:', platform.platform())"
    if command -v lscpu >/dev/null; then lscpu | grep -E "Model name|^CPU\(s\)"; else sysctl -n machdep.cpu.brand_string hw.ncpu 2>/dev/null; fi
    if [[ -r /proc/meminfo ]]; then grep MemTotal /proc/meminfo; else sysctl -n hw.memsize 2>/dev/null; fi
  } > results/test_env.txt
  cat results/test_env.txt
fi

# 빠른 것부터
run random       random     '{}' ''
run popularity   popularity '{}' ''
run p3_beta0_final p3  '{"alpha": 1.25, "beta": 0.0}' _beta0_final
run p3_final       p3  '{"alpha": 0.75, "beta": 0.375}' _final
run rwr_beta0_final rwr '{"restart": 0.9, "beta": 0.0, "max_iter": 200}' _beta0_final
run rwr_final       rwr '{"restart": 0.9, "beta": 0.375, "max_iter": 200}' _final
run itemcf_final     itemcf     '{"n_neighbors": 2000}' _final
run itemcf_lsh_final itemcf_lsh '{"n_neighbors": 2000, "b": 200, "r": 1}' _final
run mf_final mf '{"n_factors": 256, "reg": 0.1, "neg_ratio": 12, "lr": 0.01, "epochs": 120}' _final

[[ -n "${DRY_RUN:-}" ]] && exit 0

RUNS=(Random=random Popularity=popularity MF=mf_final ItemCF=itemcf_final ItemCF_LSH=itemcf_lsh_final
      RWR_beta0=rwr_beta0_final RWR=rwr_final P3alpha=p3_beta0_final RP3beta=p3_final)
"$PY" scripts/make_tables.py --stage test --runs "${RUNS[@]}"
# H1: RWR_beta0:MF, RWR_beta0:ItemCF / H2: RWR:RWR_beta0 / H3: ItemCF_LSH:ItemCF / 기준선 대비: RWR:RP3beta, MF:Popularity
PAIRS=(RWR_beta0:MF RWR_beta0:ItemCF RWR:RWR_beta0 RWR:RP3beta ItemCF_LSH:ItemCF MF:Popularity)
for scope in all reachable; do
  "$PY" scripts/bootstrap_table.py --stage test --scope "$scope" --runs "${RUNS[@]}" --pairs "${PAIRS[@]}"
done
echo "[$(date '+%H:%M:%S')] 완료: results/tables/compare_test.md, results/tables/bootstrap_test_{all,reachable}.md"

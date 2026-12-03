#!/bin/bash
# Driver for the separate A100 pipeline (jobs/make_a100_jobs.py). Run detached: setsid nohup bash jobs/a100_redo.sh >/dev/null 2>&1 &
#   train logs -> predictor -> predictor runs;  in parallel: runs without a predictor;  then: dev choices -> baselines
# Failed jobs are resubmitted, up to 2 retries each. Progress: jobs/logs/a100_redo.log
cd /data/cl/u/mjwei/tinyml
PY=/data/cl/u/mjwei/coverspec_env/venv/bin/python
L=jobs/logs; log=$L/a100_redo.log; tries=$L/a100_redo.retries; : > $tries
say() { echo "$(date '+%m-%d %H:%M') $*" >> $log; }
missing() { grep '^go "' jobs/a100/submit_$1.sh | while read -r _ out name; do out=${out//\"/}; [ -f "$out/DONE" ] || echo "$name"; done; }
run_stage() {   # run_stage <stage> [nice]
  $PY jobs/make_a100_jobs.py $1 >> $log 2>&1 || { say "STOP: could not generate stage $1"; return 1; }
  say "stage $1: $(NICE=$2 bash jobs/a100/submit_$1.sh | tail -1)"
  while true; do
    sleep 300
    q=$(squeue -h -u "$USER" -o %j) || continue   # squeue hiccup: do not mistake it for an empty queue
    left=0
    for name in $(missing $1); do
      if grep -qxF -- "$name" <<< "$q"; then left=$((left+1)); continue; fi
      n=$(grep -cxF -- "$name" $tries)
      if [ "$n" -ge 2 ]; then grep -qxF "gave-up $name" $tries || { echo "gave-up $name" >> $tries; say "$name: gave up after 2 retries"; }; continue; fi
      echo "$name" >> $tries; say "$name not finished -> $(sbatch --parsable ${2:+--nice=$2} jobs/a100/$name.sbatch) (retry $((n+1)))"; left=$((left+1))
    done
    [ "$left" = 0 ] && break
  done
  m=$(missing $1 | wc -l); say "stage $1 finished, $m runs missing"
  [ "$m" = 0 ] || { say "STOP: stage $1 incomplete"; return 1; }
}
cpu_job() {     # cpu_job <script> <output file>: up to 3 tries
  for t in 1 2 3; do [ -f "$2" ] && return 0; sbatch --wait jobs/a100/$1.sbatch > /dev/null; sleep 60; done
  [ -f "$2" ] || { say "STOP: $1 failed, see $L/a100-*$1*.out"; return 1; }
}
say "START separate pipelines"
run_stage a6000 & a6=$!
run_stage eval 500 & ev=$!                        # lower priority than the training logs
sleep 60
run_stage train || exit 1
cpu_job predictor a100/predictors/Qwen3-1.7B/metrics.json || exit 1
say "A100 predictor trained"
run_stage predictor & pr=$!
wait $ev || exit 1
cpu_job choose a100/figures/granularity/deployable_geomean.csv || exit 1
say "dev choices made from A100 runs"
run_stage baselines || exit 1
wait $pr || exit 1
wait $a6 || exit 1
$PY analysis/check_gpu_separation.py >> $log 2>&1 || { say "STOP: pipelines are mixed"; exit 1; }
say "ALL DONE"

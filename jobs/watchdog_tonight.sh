#!/bin/bash
# Overnight retry loop (runner, 2026-12-01). Every 5 min: resubmit jobs that FAILED / TIMEOUT / OOM / NODE_FAIL
# (preemptions requeue by themselves), up to 2 retries each, unless their output has a DONE file.
# Writes jobs/STATUS_TONIGHT.md. Stop: touch jobs/PAUSE_TONIGHT, or kill the process.
cd /data/cl/u/mjwei/tinyml
retries=jobs/logs/watchdog_tonight.retries; touch $retries
log=jobs/logs/watchdog_tonight.log
while true; do
  [ -f jobs/PAUSE_TONIGHT ] && { sleep 300; continue; }
  sacct -u mjwei -S 2026-12-01T02:00 -n -X -P -o JobID,JobName,State 2>/dev/null | grep -v "|bk-" | \
  while IFS='|' read -r id name state; do
    case "$state" in FAILED*|TIMEOUT*|OUT_OF_ME*|NODE_FAIL*) ;; *) continue ;; esac
    grep -q "^$id$" $retries.handled 2>/dev/null && continue
    echo "$id" >> $retries.handled
    script=$(ls jobs/live/$name.sbatch jobs/live_v2/$name.sbatch jobs/regime/$name.sbatch 2>/dev/null | head -1)
    [ -z "$script" ] && { echo "$(date +%H:%M) $state $name ($id): no script found, skipped" >> $log; continue; }
    out=$(grep -o -- '--out [^ ]*' "$script" | tail -1 | cut -d' ' -f2)
    [ -n "$out" ] && [ -f "$out/DONE" ] && { echo "$(date +%H:%M) $state $name: output DONE, not resubmitted" >> $log; continue; }
    n=$(grep -c "^$name$" $retries)
    if [ "$n" -ge 2 ]; then echo "$(date +%H:%M) $state $name ($id): gave up after 2 retries" >> $log; continue; fi
    echo "$name" >> $retries
    new=$(sbatch --parsable "$script")
    echo "$(date +%H:%M) $state $name ($id) -> resubmitted as $new (retry $((n+1)))" >> $log
  done
  { echo "# Tonight's runs, $(date '+%Y-%m-%d %H:%M')"; echo
    echo "| state | jobs |"; echo "|---|---|"
    sacct -u mjwei -S 2026-12-01T02:00 -n -X -P -o JobName,State 2>/dev/null | grep -v "^bk-" | cut -d'|' -f2 | cut -d' ' -f1 | sort | uniq -c | awk '{print "| "$2" | "$1" |"}'
    echo; echo "Live runs done: $(ls results_live/*/*/*/seed*/*/DONE 2>/dev/null | wc -l)  controls done: $(ls results_control/*/*/*/seed*/*/DONE 2>/dev/null | wc -l)  grid done: $(ls results_grid/*/*/*/seed*/*/DONE 2>/dev/null | wc -l)"
    echo; echo "Retries/skips:"; tail -20 $log 2>/dev/null; } > jobs/STATUS_TONIGHT.md
  sleep 300
done

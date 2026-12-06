#!/bin/bash
# Stage 2: variants around the best stage-1 windows (select half), then confirmation of stage-1 winners (confirm half).
# s6 damped K=2 is the stage-1 winner on select; the other confirm rows are reported for context only.
cd /workspace/viloop && . .venv/bin/activate
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=4
CK=checkpoints/qwen35_08b_info_s0/epoch3
P=${P:-6}
run() { # name args...
  n=$1; shift
  python -u scripts/eval_openqa.py --bench infographic_single_val --model-id $CK --run-name loop_$n "$@" > loop_logs/$n.log 2>&1
  echo "$n exit $?" >> loop_logs/done.txt
}
export -f run; export CK
{
  echo "sel_damp_s6_l4_k3 --subset select --loop-k 3 --loop-start 6"
  echo "sel_damp_s2_l4_k3 --subset select --loop-k 3 --loop-start 2"
  echo "sel_last_s6_l4_k2 --subset select --loop-k 2 --loop-start 6 --loop-cache last"
  echo "con_base --subset confirm"
  echo "con_damp_s6_l4_k2 --subset confirm --loop-k 2 --loop-start 6"
  echo "con_damp_s2_l4_k2 --subset confirm --loop-k 2 --loop-start 2"
  echo "con_damp_s10_l4_k2 --subset confirm --loop-k 2 --loop-start 10"
  echo "con_naive_s10_l4_k2 --subset confirm --loop-k 2 --loop-start 10 --loop-mode naive"
} | xargs -P $P -I{} bash -c 'run {}'
echo STAGE2_END >> loop_logs/done.txt

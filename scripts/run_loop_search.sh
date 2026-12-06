#!/bin/bash
# Inference-only loop search on the "select" half of the infographic val split (epoch-3 checkpoint, no training).
# Stage 1: window position (4 layers, K=2, damped, exact cache). Reference: naive looping, whole decoder.
# Latency is not comparable here: several processes share the GPU.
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
mkdir -p loop_logs
{
  echo "sel_base --subset select"
  for s in 2 4 6 8 9 10 11 12 13 14 16 18; do echo "sel_damp_s${s}_l4_k2 --subset select --loop-k 2 --loop-start $s --loop-len 4"; done
  echo "sel_naive_s10_l4_k2 --subset select --loop-k 2 --loop-start 10 --loop-len 4 --loop-mode naive"
  echo "sel_naive_s0_l24_k2 --subset select --loop-k 2 --loop-start 0 --loop-len 24 --loop-mode naive"
  echo "sel_damp_s0_l24_k2 --subset select --loop-k 2 --loop-start 0 --loop-len 24"
} | xargs -P $P -I{} bash -c 'run {}'
echo STAGE1_END >> loop_logs/done.txt

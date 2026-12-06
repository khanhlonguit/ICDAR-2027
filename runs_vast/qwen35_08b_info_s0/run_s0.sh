#!/bin/bash
cd /workspace/viloop && . .venv/bin/activate
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
RUN=qwen35_08b_info_s0
python -u scripts/train_vlm.py --run-name $RUN --micro-batch 4 > train.log 2>&1 || { echo "TRAIN_FAILED $?" >> chain.log; exit 1; }
echo TRAIN_DONE >> chain.log
python -u scripts/eval_openqa.py --bench infographic_single_val --model-id checkpoints/$RUN/epoch3 --run-name ${RUN}_ep3 > eval_ep3.log 2>&1; echo "EVAL_EP3 $?" >> chain.log
python -u scripts/eval_openqa.py --bench infographic_single_val --model-id Qwen/Qwen3.5-0.8B --run-name qwen35_08b_zeroshot > eval_zs.log 2>&1; echo "EVAL_ZS $?" >> chain.log
echo CHAIN_END >> chain.log

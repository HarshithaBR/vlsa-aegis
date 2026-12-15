#!/bin/bash
# collection -> LoRA training -> filter-off evaluation (LoRA) -> base model on the unseen paraphrase
cd /home/yogita/vlsa-aegis/hri_setup/scripts
# (collection already finished)
echo "collection done $(date)"
export MUJOCO_GL=egl PYTHONPATH=/home/yogita/vlsa-aegis/safelibero:/home/yogita/vlsa-aegis/hri_setup/src
CK=$(ls -d ~/.cache/huggingface/hub/models--openvla--openvla-7b-finetuned-libero-spatial/snapshots/*)
R=/home/yogita/vlsa-aegis/results/how_lora
PY=~/anaconda3/envs/aegis/bin/python
$PY finetune_how_lora.py --ckpt "$CK" --epochs 2 --max-minutes 75 > $R/train.log 2>&1 || { echo "train failed $(date)"; exit 1; }
echo "train done $(date)"
mkdir -p $R/eval_lora $R/eval_base
$PY run_factorial_eval.py --episodes 0-7 --levels L0 L2 Lpara Linv --filters nocbf --no-stock --video-episodes 0 \
    --ckpt "$CK" --adapter $R/adapter --out $R/eval_lora > $R/eval_lora/run.log 2>&1
echo "eval lora exit $? $(date)"
$PY run_factorial_eval.py --episodes 0-7 --levels Lpara --filters nocbf --no-stock --video-episodes 0 \
    --ckpt "$CK" --out $R/eval_base > $R/eval_base/run.log 2>&1
echo "eval base exit $? $(date)"

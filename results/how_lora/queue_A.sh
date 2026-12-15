#!/bin/bash
cd /home/yogita/vlsa-aegis/hri_setup/scripts
while pgrep -f "collectB" >/dev/null; do sleep 30; done
export MUJOCO_GL=egl PYTHONPATH=/home/yogita/vlsa-aegis/safelibero:/home/yogita/vlsa-aegis/hri_setup/src
CK=$(ls -d ~/.cache/huggingface/hub/models--openvla--openvla-7b-finetuned-libero-spatial/snapshots/*)
R=/home/yogita/vlsa-aegis/results/how_lora
~/anaconda3/envs/aegis/bin/python run_factorial_eval.py --tasks stove table_center next_to_plate next_to_ramekin --episodes 8-22 --levels L0 --filters cbfZm4 nocbf --no-stock --video-episodes "" --ckpt "$CK" --out $R/collectA --record-dir $R/data > $R/collectA/run.log 2>&1
echo "A exit $? $(date)"

#!/bin/sh
# One resumable chunk of the display-refiner run (configs/${CONFIG:-dbnet-refine2.yaml}); rerun until the log says done.
#   . gen/joint_env.sh && sh train/refine_chunk.sh [until-step]
set -e
H=${ONEOCR_HOME:-$HOME/oneocr}
export ONEOCR_CROPS=${ONEOCR_CROPS:-$H/u199/crops} ONEOCR_SCAN=${ONEOCR_SCAN:-$H/u199/scan}
export ONEOCR_DET_START=${ONEOCR_DET_START:-$H/runs/dbnet-refine/final.pt}
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv; uptime
uv run python -m train.detect configs/${CONFIG:-dbnet-refine2.yaml} ${1:+--until $1}

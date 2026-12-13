# Environment of the joint detector and recognizer configs (source it; ONEOCR_HOME is the worker's data root).
#   . gen/joint_env.sh && uv run python -m train.detect configs/dbnet-joint.yaml --until 2000
export ONEOCR_HOME=${ONEOCR_HOME:-$HOME/oneocr}
D=$ONEOCR_HOME/data
export ONEOCR_DATASETS=$ONEOCR_HOME/datasets
export ONEOCR_PAGES=$D/pages/light ONEOCR_PAGES_DARK=$D/pages/dark
export ONEOCR_WEB_WINDOWS=$D/replay/web-windows
export ONEOCR_DISPLAY=$D/display ONEOCR_DISPLAY_SCENES=$D/display/scenes ONEOCR_DEVICE_PAGES=$D/display/pages-devices
export ONEOCR_DISPLAY_POOL=${ONEOCR_DISPLAY_POOL:-$ONEOCR_HOME/u191/work2/pool}
export ONEOCR_DET_BASE=$ONEOCR_HOME/runs/dbnet-base/det-0.3.0.pt
export ONEOCR_JOINT=$D/replay/lines-joint ONEOCR_WEB=$D/replay/web-lines ONEOCR_CORD=$D/replay/cord-lines
export ONEOCR_GEN=$D/replay/gen-receipts ONEOCR_PHONE=$D/replay/phone-lines/phone-v4/finder
export ONEOCR_START=$ONEOCR_HOME/runs/crnn-073/ck.pt

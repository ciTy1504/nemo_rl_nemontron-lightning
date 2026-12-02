#!/bin/bash
# =============================================================================
# launch.sh — nộp một stage lên Slurm qua ray.sub của NeMo-RL.
#
#   bash scripts/launch.sh <stage> [override Hydra ...]
#
#   stage    config                         node mặc định
#   smoke_a  smoke_a_selfdistill.yaml        4  (2 train + 1 vLLM + 1 teacher)
#   smoke_b  smoke_b_two_teachers.yaml       5  (2 train + 1 vLLM + 2 teacher)
#   smoke_c  smoke_c_megatron_ckpt.yaml      4  (như A, nạp checkpoint Megatron; cần patch)
#   mopd_kb  mopd_kb.yaml                    6  (2 train + 2 vLLM + 2 teacher; +1 mỗi teacher)
#
# Đổi số node: NODES=7 bash scripts/launch.sh mopd_kb cluster.num_nodes=7
# Kết quả: $WORK_DIR/runs/<stage>_<thời gian>/{logs,ckpt,slurm-*.out}
# =============================================================================
set -euo pipefail
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$SRC_DIR/env.sh"   # export trước sbatch → mọi node (và container) thấy cùng biến

STAGE=${1:?"Thiếu stage: smoke_a | smoke_b | smoke_c | mopd_kb"}
shift
case "$STAGE" in
  smoke_a) CFG=smoke_a_selfdistill.yaml;   DEFAULT_NODES=4 ;;
  smoke_b) CFG=smoke_b_two_teachers.yaml;  DEFAULT_NODES=5 ;;
  smoke_c) CFG=smoke_c_megatron_ckpt.yaml; DEFAULT_NODES=4 ;;
  mopd_kb) CFG=mopd_kb.yaml;               DEFAULT_NODES=6 ;;
  *) echo "Stage không hợp lệ: $STAGE"; exit 1 ;;
esac
NODES=${NODES:-$DEFAULT_NODES}

# Kiểm điều kiện trước khi chiếm GPU.
CFG_PATH="examples/configs/recipes/llm/ailab_mopd/$CFG"
[[ -f "$NEMO_RL_DIR/$CFG_PATH" ]] || { echo "Chưa cài config. Chạy scripts/00_setup.sh"; exit 1; }
[[ -f "$LIGHTNING_HF_DIR/config.json" ]] || { echo "Chưa có model. Chạy scripts/01_prepare_model.sh"; exit 1; }
[[ -f "$MOPD_TRAIN_JSONL" ]] || { echo "Chưa có data $MOPD_TRAIN_JSONL. Chạy scripts/02_make_smoke_data.py"; exit 1; }
if [[ "$STAGE" == smoke_c || "$STAGE" == mopd_kb ]]; then
  grep -q "detect_megatron_checkpoint" "$NEMO_RL_DIR/nemo_rl/models/policy/teacher_worker_group.py" \
    || { echo "Chưa áp patch teacher. Chạy scripts/00_setup.sh"; exit 1; }
fi
if [[ "$STAGE" == smoke_c ]]; then
  [[ -f "$LIGHTNING_MCORE_DIR/iter_0000000/run_config.yaml" ]] \
    || { echo "Chưa có checkpoint Megatron $LIGHTNING_MCORE_DIR. Chạy smoke_a trước (nó convert)."; exit 1; }
fi

RUN_ID="${STAGE}_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$WORK_DIR/runs/$RUN_ID"
mkdir -p "$RUN_DIR"
export BASE_LOG_DIR="$RUN_DIR/ray_logs"

EXTRA="$*"
export COMMAND="cd $NEMO_RL_DIR && source $SRC_DIR/env.sh && \
uv run examples/nemo_gym/run_grpo_nemo_gym.py \
  --config $CFG_PATH \
  cluster.num_nodes=$NODES \
  logger.log_dir=$RUN_DIR/logs \
  checkpointing.checkpoint_dir=$RUN_DIR/ckpt \
  $EXTRA 2>&1 | tee $RUN_DIR/driver.log"
# Smoke: chạy luôn bước kiểm trên head node, trong container, sau khi train xong.
if [[ "$STAGE" == smoke_* ]]; then
  COMMAND="$COMMAND; cd $NEMO_RL_DIR && uv run --no-sync python $SRC_DIR/scripts/check_smoke.py \
--stage $STAGE --run-dir $RUN_DIR 2>&1 | tee $RUN_DIR/check.log"
fi
export CONTAINER
export MOUNTS="$WORK_DIR:$WORK_DIR,$NEMO_RL_DIR:$NEMO_RL_DIR,$SRC_DIR:$SRC_DIR"
export GPUS_PER_NODE=8

cd "$NEMO_RL_DIR"
sbatch \
  --nodes="$NODES" \
  --account="$SLURM_ACCOUNT" \
  --partition="$SLURM_PARTITION" \
  --time="$SLURM_TIME" \
  --gres=gpu:8 \
  --job-name="$RUN_ID" \
  --output="$RUN_DIR/slurm-%j.out" \
  ray.sub

echo "[launch] $STAGE → $RUN_DIR ($NODES node)"
echo "[launch] Theo dõi: tail -f $RUN_DIR/driver.log"
echo "[launch] Smoke tự kiểm khi xong: cat $RUN_DIR/check.log"

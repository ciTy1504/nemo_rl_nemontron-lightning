#!/bin/bash
# =============================================================================
# Đường dẫn và biến môi trường dùng chung. SỬA KHỐI "CẦN SỬA" CHO CLUSTER CỦA BẠN.
# Mọi thư mục phải nằm trên filesystem chia sẻ, mount vào container ở CÙNG đường
# dẫn (launch.sh làm việc này), vì cache convert được đặt tên theo realpath.
# =============================================================================

export MOPD_SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------- CẦN SỬA ----------------------------------------
# NeMo-RL đã tải sẵn trong folder này (commit dfe2dcd7, đủ submodule).
export NEMO_RL_DIR=${NEMO_RL_DIR:-$MOPD_SRC_DIR/NeMo-RL}
export WORK_DIR=/shared/ailab/mopd_work                # model, cache, data, kết quả
export CONTAINER=/shared/ailab/containers/nemo-rl-ailab-mopd.sqsh
export SLURM_ACCOUNT=your_account
export SLURM_PARTITION=your_partition
export SLURM_TIME=02:00:00                             # smoke: 2 giờ là dư

# Checkpoint cho bản chạy thật (mopd_kb.yaml). Thư mục Megatron:
#   - NeMo-RL:          .../step_N/policy/weights
#   - Megatron-Bridge:  thư mục gốc chứa iter_*/run_config.yaml
export SFT_REF_CKPT=/shared/ailab/ckpt/sft_ref
export KB1_CKPT=/shared/ailab/ckpt/kb1
export KB2_CKPT=/shared/ailab/ckpt/kb2
export KB3_CKPT=/shared/ailab/ckpt/kb3
# -----------------------------------------------------------------------------

export LIGHTNING_REPO_ID=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16

# Model: tải từ HF đúng một lần (01_prepare_model.sh), sau đó chỉ đọc local.
export LIGHTNING_HF_DIR=$WORK_DIR/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
export LIGHTNING_CONFIG_DIR=$WORK_DIR/models/lightning-config-only   # config + tokenizer, không weights
export LIGHTNING_HF_ALIAS_A=$WORK_DIR/models/alias_teacher_a         # symlink, cho smoke B
export LIGHTNING_HF_ALIAS_B=$WORK_DIR/models/alias_teacher_b

# Cache. NeMo-RL convert HF → Megatron một lần vào đây, đặt tên theo realpath:
#   $NRL_MEGATRON_CHECKPOINT_DIR/model_<realpath, '/' đổi thành '_'>
export HF_HOME=$WORK_DIR/hf_home
export HF_DATASETS_CACHE=$HF_HOME/datasets
export NRL_MEGATRON_CHECKPOINT_DIR=$WORK_DIR/megatron_cache
export LIGHTNING_MCORE_DIR=$NRL_MEGATRON_CHECKPOINT_DIR/model_$(realpath -m "$LIGHTNING_HF_DIR" | tr '/' '_')

# Không gọi HF Hub khi train. 01_prepare_model.sh tự bật lại khi tải.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Data NeMo Gym (02_make_smoke_data.py ghi smoke; bản thật thay bằng data cyber).
export MOPD_TRAIN_JSONL=$WORK_DIR/data/smoke_train.jsonl
export MOPD_VAL_JSONL=$WORK_DIR/data/smoke_val.jsonl

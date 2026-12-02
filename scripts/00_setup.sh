#!/bin/bash
# =============================================================================
# 00_setup.sh — chuẩn bị NeMo-RL (vendored trong repo): áp patch, cài config.
# Chạy MỘT lần trên login node. Chạy lại an toàn (idempotent).
# NeMo-RL nằm sẵn trong NeMo-RL/ dưới dạng file thường (xem VENDORED.md),
# không còn là repo git riêng, nên không cần clone hay kéo submodule.
# =============================================================================
set -euo pipefail
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$SRC_DIR/env.sh"

PATCH="$SRC_DIR/patches/teacher_megatron_ckpt.patch"
CFG_DST="$NEMO_RL_DIR/examples/configs/recipes/llm/ailab_mopd"

for d in "$NEMO_RL_DIR/nemo_rl" \
         "$NEMO_RL_DIR/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/src" \
         "$NEMO_RL_DIR/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/3rdparty/Megatron-LM/megatron" \
         "$NEMO_RL_DIR/3rdparty/Gym-workspace/Gym/nemo_gym" \
         "$NEMO_RL_DIR/3rdparty/Automodel-workspace/Automodel"; do
  [[ -d "$d" ]] || { echo "[setup] Thiếu $d. NeMo-RL vendored không đầy đủ (xem VENDORED.md)."; exit 1; }
done

# Áp patch bằng `git apply` với đường dẫn tính từ gốc repo chứa NeMo-RL
# (NeMo-RL/ là thư mục con của repo này). Nếu không nằm trong repo git nào thì
# áp trực tiếp trong NEMO_RL_DIR.
echo "[setup] Áp patch teacher nạp checkpoint Megatron..."
if TOP=$(git -C "$NEMO_RL_DIR" rev-parse --show-toplevel 2>/dev/null); then
  PREFIX=$(git -C "$NEMO_RL_DIR" rev-parse --show-prefix)
  APPLY=(git -C "$TOP" apply --directory="${PREFIX%/}")
else
  APPLY=(git -C "$NEMO_RL_DIR" apply)
fi
if "${APPLY[@]}" --reverse --check "$PATCH" 2>/dev/null; then
  echo "        Patch đã áp từ trước, bỏ qua."
elif "${APPLY[@]}" --check "$PATCH"; then
  "${APPLY[@]}" "$PATCH"
  echo "        Đã áp: NeMo-RL/nemo_rl/models/policy/teacher_worker_group.py"
else
  echo "[setup] LỖI: patch không áp được (file đích đã đổi?). Xem README §7."
  exit 1
fi

echo "[setup] Cài config vào $CFG_DST ..."
mkdir -p "$CFG_DST"
cp "$SRC_DIR"/configs/*.yaml "$CFG_DST"/

mkdir -p "$WORK_DIR"/{models,data,runs} "$HF_HOME" "$HF_DATASETS_CACHE" "$NRL_MEGATRON_CHECKPOINT_DIR"
echo "[setup] Xong. Tiếp theo: bash $SRC_DIR/scripts/01_prepare_model.sh"

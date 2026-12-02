#!/bin/bash
# =============================================================================
# 01_prepare_model.sh — tải Lightning từ HF ĐÚNG MỘT LẦN, dựng thư mục phụ.
#   1. $LIGHTNING_HF_DIR      : bản HF đầy đủ (~60 GB). Bỏ qua nếu đã có.
#   2. $LIGHTNING_CONFIG_DIR  : bản sao không weights (config, tokenizer, code).
#   3. $LIGHTNING_HF_ALIAS_A/B: hai symlink tới (1), dùng cho smoke B.
# Repo có thể cần chấp nhận license trên HF: đặt HF_TOKEN trước khi chạy.
# =============================================================================
set -euo pipefail
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$SRC_DIR/env.sh"

if [[ -f "$LIGHTNING_HF_DIR/config.json" ]] && ls "$LIGHTNING_HF_DIR"/*.safetensors >/dev/null 2>&1; then
  echo "[model] Đã có $LIGHTNING_HF_DIR, không tải lại."
else
  echo "[model] Tải $LIGHTNING_REPO_ID → $LIGHTNING_HF_DIR (một lần duy nhất)"
  mkdir -p "$LIGHTNING_HF_DIR"
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 \
    uvx --from huggingface-hub hf download "$LIGHTNING_REPO_ID" --local-dir "$LIGHTNING_HF_DIR"
fi

echo "[model] Dựng thư mục config-only: $LIGHTNING_CONFIG_DIR"
rm -rf "$LIGHTNING_CONFIG_DIR"
mkdir -p "$LIGHTNING_CONFIG_DIR"
# Copy mọi file trừ weights và index của weights. Giữ *.py (code remote nếu có).
find "$LIGHTNING_HF_DIR" -maxdepth 1 -type f \
  ! -name '*.safetensors' ! -name '*.safetensors.index.json' \
  ! -name '*.bin' ! -name '*.pt' ! -name '*.pth' \
  -exec cp {} "$LIGHTNING_CONFIG_DIR"/ \;
ls -la "$LIGHTNING_CONFIG_DIR"

echo "[model] Symlink cho smoke B"
ln -sfn "$LIGHTNING_HF_DIR" "$LIGHTNING_HF_ALIAS_A"
ln -sfn "$LIGHTNING_HF_DIR" "$LIGHTNING_HF_ALIAS_B"

echo "[model] Checkpoint Megatron sẽ được smoke A tạo ở:"
echo "        $LIGHTNING_MCORE_DIR"
echo "[model] Tiếp theo: python3 $SRC_DIR/scripts/02_make_smoke_data.py"

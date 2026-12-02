# Source bên thứ ba đi kèm (vendored)

`NeMo-RL/` là bản sao nguyên trạng của NVIDIA NeMo-RL và các submodule, lưu thẳng vào repo này dưới dạng file (đã bỏ metadata `.git`). Chưa sửa gì; patch trong `patches/` được `scripts/00_setup.sh` áp lên khi cài đặt.

| Thư mục | Upstream | Commit |
|---|---|---|
| `NeMo-RL/` | https://github.com/NVIDIA-NeMo/RL | `dfe2dcd7d03e61e1cd3564ab6c03e3d06acb5408` (v0.8.0, 2026-11-26) |
| `NeMo-RL/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/` | https://github.com/NVIDIA-NeMo/Megatron-Bridge | `ae0a1b026f52517c55cf19416510f7f895a24c0c` |
| `NeMo-RL/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/3rdparty/Megatron-LM/` | https://github.com/NVIDIA/Megatron-LM | `e0a4bfed7f1e233b857187ceff0104645858d7d1` |
| `NeMo-RL/3rdparty/Automodel-workspace/Automodel/` | https://github.com/NVIDIA-NeMo/Automodel | `b916107a5ce8e77a3f18682f8b0eaa46a4b54389` |
| `NeMo-RL/3rdparty/Gym-workspace/Gym/` | https://github.com/NVIDIA-NeMo/Gym | `9e2e5d0ad0d1723acef1b63beb28292da16f7c5b` |

Giấy phép: giữ nguyên file `LICENSE` của từng project (Apache 2.0 cho NeMo-RL, Megatron-Bridge, Automodel, Gym; Megatron-LM theo `LICENSE` trong thư mục của nó).

Các file `.gitmodules` bên trong `NeMo-RL/` chỉ còn để tham khảo; git của repo này không dùng chúng.

Muốn lấy lại bản gốc có lịch sử git:
```bash
git clone https://github.com/NVIDIA-NeMo/RL.git NeMo-RL-upstream
cd NeMo-RL-upstream && git checkout dfe2dcd7 && git submodule update --init --recursive
```

#!/usr/bin/env python3
"""Tạo data smoke cho MOPD từ file example.jsonl có sẵn trong NeMo Gym.

Mỗi domain = một agent NeMo Gym. Script gắn ``agent_ref.name`` (khoá định tuyến
teacher) vào từng dòng, nhân bản cho đủ số dòng, trộn hai domain rồi ghi ra
``$MOPD_TRAIN_JSONL`` và ``$MOPD_VAL_JSONL``. Chỉ dùng thư viện chuẩn.

Ví dụ:
    source env.sh && python3 scripts/02_make_smoke_data.py --per-domain 64
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter

# domain agent name -> example file trong repo Gym (đã kiểm ở Gym commit 9e2e5d0a)
SMOKE_DOMAINS = {
    "math_with_judge_simple_agent": "resources_servers/math_with_judge/data/example.jsonl",
    "mcqa_simple_agent": "resources_servers/mcqa/data/example.jsonl",
}


def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        sys.exit(f"[data] File rỗng: {path}")
    for i, row in enumerate(rows):
        if "responses_create_params" not in row:
            sys.exit(f"[data] {path} dòng {i}: thiếu responses_create_params")
    return rows


def tag(rows: list[dict], agent_name: str) -> list[dict]:
    out = []
    for row in rows:
        row = dict(row)
        row["agent_ref"] = {"type": "responses_api_agents", "name": agent_name}
        out.append(row)
    return out


def repeat_to(rows: list[dict], n: int) -> list[dict]:
    return [rows[i % len(rows)] for i in range(n)]


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gym-dir", default=os.path.join(os.environ.get("NEMO_RL_DIR", ""), "3rdparty/Gym-workspace/Gym"))
    p.add_argument("--train-out", default=os.environ.get("MOPD_TRAIN_JSONL"))
    p.add_argument("--val-out", default=os.environ.get("MOPD_VAL_JSONL"))
    p.add_argument("--per-domain", type=int, default=64, help="số dòng train mỗi domain (nhân bản từ example)")
    p.add_argument("--val-per-domain", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if not args.train_out or not args.val_out:
        sys.exit("[data] Thiếu đường dẫn ra. Chạy `source env.sh` trước, hoặc truyền --train-out/--val-out.")

    train, val = [], []
    for agent, rel in SMOKE_DOMAINS.items():
        src = os.path.join(args.gym_dir, rel)
        if not os.path.isfile(src):
            sys.exit(f"[data] Không thấy {src}. Đã chạy 00_setup.sh (kéo submodule Gym) chưa?")
        rows = tag(load_rows(src), agent)
        train += repeat_to(rows, args.per_domain)
        val += repeat_to(rows, args.val_per_domain)

    rng = random.Random(args.seed)
    rng.shuffle(train)
    write_jsonl(args.train_out, train)
    write_jsonl(args.val_out, val)

    for name, rows, path in (("train", train, args.train_out), ("val", val, args.val_out)):
        counts = Counter(r["agent_ref"]["name"] for r in rows)
        print(f"[data] {name}: {len(rows)} dòng → {path}")
        for agent, c in sorted(counts.items()):
            print(f"         {agent}: {c}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Gắn domain (agent_ref.name) vào data NeMo Gym rồi gộp thành một file train.

Dùng cho bản chạy thật: mỗi domain một file jsonl (dòng NeMo Gym, có
``responses_create_params``), mỗi domain một tên agent trùng với khoá trong
``on_policy_distillation.teacher_model_by_agent_name``.

Ví dụ (3 domain, trộn theo tỉ lệ 0,35 : 0,35 : 0,30 như A01):
    python3 scripts/tag_domain.py \\
        --domain pentest.jsonl:pentest_agent:0.35 \\
        --domain soc.jsonl:soc_agent:0.35 \\
        --domain ctf.jsonl:ctf_agent:0.30 \\
        --total 60000 --out $WORK_DIR/data/mopd_train.jsonl

Bỏ tỉ lệ (``file:agent``) thì lấy toàn bộ file. Dòng đã có agent_ref khác tên sẽ
báo lỗi, trừ khi truyền --overwrite.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter


def parse_domain(spec: str) -> tuple[str, str, float | None]:
    parts = spec.rsplit(":", 2)
    if len(parts) == 3:
        try:
            return parts[0], parts[1], float(parts[2])
        except ValueError:
            pass
    path, agent = spec.rsplit(":", 1)
    return path, agent, None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", action="append", required=True, help="file.jsonl:agent_name[:tỉ_lệ]")
    p.add_argument("--out", required=True)
    p.add_argument("--total", type=int, default=None, help="tổng số dòng khi dùng tỉ lệ")
    p.add_argument("--overwrite", action="store_true", help="ghi đè agent_ref sẵn có")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    specs = [parse_domain(s) for s in args.domain]
    use_ratio = any(r is not None for _, _, r in specs)
    if use_ratio and (args.total is None or any(r is None for _, _, r in specs)):
        sys.exit("[tag] Dùng tỉ lệ thì mọi --domain phải có tỉ lệ và phải truyền --total.")

    out_rows: list[dict] = []
    for path, agent, ratio in specs:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for i, row in enumerate(rows):
            if "responses_create_params" not in row:
                sys.exit(f"[tag] {path} dòng {i}: thiếu responses_create_params (không phải dòng NeMo Gym)")
            old = (row.get("agent_ref") or {}).get("name")
            if old and old != agent and not args.overwrite:
                sys.exit(f"[tag] {path} dòng {i}: đã có agent_ref '{old}' ≠ '{agent}'. Dùng --overwrite nếu muốn ghi đè.")
            row["agent_ref"] = {"type": "responses_api_agents", "name": agent}
        if use_ratio:
            n = round(args.total * ratio)
            rng.shuffle(rows)
            rows = [rows[i % len(rows)] for i in range(n)]  # thiếu thì lặp lại
        out_rows += rows

    rng.shuffle(out_rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter(r["agent_ref"]["name"] for r in out_rows)
    print(f"[tag] {len(out_rows)} dòng → {args.out}")
    for agent, c in sorted(counts.items()):
        print(f"        {agent}: {c} ({c / len(out_rows):.1%})")
    print("[tag] Nhớ: mỗi tên agent trên phải có trong teacher_model_by_agent_name và trong config NeMo Gym.")


if __name__ == "__main__":
    main()

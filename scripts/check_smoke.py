#!/usr/bin/env python3
"""Kiểm kết quả smoke MOPD từ log TensorBoard của NeMo-RL.

Smoke A/B/C đều là tự distill (teacher = student cùng weights), nên tín hiệu OPD
phải gần 0. Ngưỡng lấy theo test suite MOPD của NeMo-RL
(tests/test_suites/llm/mopd-qwen3-1.7b-3n8g-megatron-pack.sh):
  |median(train/loss)| < 0.05 và median(train/token_mult_prob_error) < 1.1.
Thêm: |median(teacher_student_logprob_gap_mean)| < 0.05, metric hữu hạn, đủ bước.
Smoke B: thấy 2 nhóm teacher. Runtime Single-Controller log metric
  teacher_model_unique; runtime async GRPO (mặc định ở đây) không log metric đó,
  nên đọc các dòng "[teacher_logprob] group=<alias>" trong driver.log.
Smoke C: driver.log có dòng teacher nạp checkpoint Megatron (in ra bởi patch).

Chạy trong container NeMo-RL (cần gói tensorboard):
    uv run --no-sync python scripts/check_smoke.py --stage smoke_a --run-dir $RUN_DIR
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import statistics
import sys

GAP_TAG = "on_policy_distillation/teacher_student_logprob_gap_mean"
MODEL_UNIQUE_TAG = "on_policy_distillation/teacher_model_unique"
ALIAS_UNIQUE_TAG = "on_policy_distillation/teacher_alias_unique"
LOSS_TAG = "train/loss"
PROB_ERR_TAG = "train/token_mult_prob_error"


def load_scalars(log_dir: str) -> dict[str, dict[int, float]]:
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        sys.exit("[check] Thiếu gói tensorboard. Chạy trong container NeMo-RL: uv run --no-sync python ...")
    files = sorted(glob.glob(os.path.join(log_dir, "**", "events*tfevents*"), recursive=True), key=os.path.getmtime)
    if not files:
        sys.exit(f"[check] Không thấy file TensorBoard dưới {log_dir} (run chưa log bước nào?)")
    data: dict[str, dict[int, float]] = {}
    for f in files:
        ea = event_accumulator.EventAccumulator(f, size_guidance={event_accumulator.SCALARS: 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            for s in ea.Scalars(tag):
                data.setdefault(tag, {})[s.step] = s.value
    return data


def find(data: dict[str, dict[int, float]], name: str) -> tuple[str, list[float]] | None:
    """Tìm tag đúng tên, nếu không có thì tag kết thúc bằng tên đó."""
    if name in data:
        tag = name
    else:
        hits = sorted(t for t in data if t.endswith(name))
        if not hits:
            return None
        tag = hits[0]
    series = data[tag]
    return tag, [series[k] for k in sorted(series)]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["smoke_a", "smoke_b", "smoke_c"])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--min-steps", type=int, default=5, help="bằng grpo.max_num_steps của smoke")
    p.add_argument("--tol", type=float, default=0.05)
    args = p.parse_args()

    data = load_scalars(os.path.join(args.run_dir, "logs"))
    results: list[tuple[str, bool, str]] = []

    def check(label: str, ok: bool, detail: str) -> None:
        results.append((label, ok, detail))

    loss = find(data, LOSS_TAG)
    gap = find(data, GAP_TAG)
    perr = find(data, PROB_ERR_TAG)

    for name, item in (("loss", loss), ("gap", gap), ("prob_error", perr)):
        if item is None:
            check(f"có metric {name}", False, "không thấy tag")
    if loss:
        check("đủ số bước", len(loss[1]) >= args.min_steps, f"{len(loss[1])} bước (cần ≥ {args.min_steps})")
        check("loss hữu hạn", all(math.isfinite(v) for v in loss[1]), loss[0])
        m = statistics.median(loss[1])
        check("|median loss| < tol", abs(m) < args.tol, f"median = {m:.4g}")
    if gap:
        check("gap hữu hạn", all(math.isfinite(v) for v in gap[1]), gap[0])
        m = statistics.median(gap[1])
        check("|median gap teacher−student| < tol", abs(m) < args.tol, f"median = {m:.4g}")
    if perr:
        m = statistics.median(perr[1])
        check("median token_mult_prob_error < 1.1", m < 1.1, f"median = {m:.4g} (vLLM so với Megatron)")

    log = os.path.join(args.run_dir, "driver.log")
    text = open(log, encoding="utf-8", errors="replace").read() if os.path.isfile(log) else ""

    if args.stage == "smoke_b":
        model_unique = find(data, MODEL_UNIQUE_TAG)
        if model_unique is not None:
            # Runtime Single-Controller log metric định tuyến.
            alias_unique = find(data, ALIAS_UNIQUE_TAG)
            check("max teacher_model_unique = 2", max(model_unique[1]) == 2, f"giá trị: {sorted(set(model_unique[1]))}")
            if alias_unique is not None:
                check("max teacher_alias_unique = 2", max(alias_unique[1]) == 2, f"giá trị: {sorted(set(alias_unique[1]))}")
        else:
            # Runtime async GRPO (legacy) không log metric đó, nhưng collector in
            # "[teacher_logprob] group=<alias> samples=..." mỗi lần gọi teacher.
            groups = sorted(set(re.findall(r"\[teacher_logprob\] group=(\S+) samples=", text)))
            check("driver.log thấy 2 nhóm teacher", len(groups) >= 2, f"nhóm: {groups or 'không có dòng [teacher_logprob]'}")

    if args.stage == "smoke_c":
        hit = "loading Megatron checkpoint" in text and "format=megatron_bridge" in text
        check("teacher nạp checkpoint Megatron (patch)", hit, log if text else "không có driver.log")

    width = max(len(r[0]) for r in results)
    print(f"\n[check] {args.stage} — {args.run_dir}")
    for label, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {label.ljust(width)}  {detail}")
    if not all(ok for _, ok, _ in results):
        opd_tags = sorted(t for t in data if "on_policy_distillation" in t or t.startswith("train/"))
        print("\n[check] Tag hiện có (để dò tên):")
        for t in opd_tags[:60]:
            print("   ", t)
        sys.exit(1)
    print("[check] TẤT CẢ PASS")


if __name__ == "__main__":
    main()

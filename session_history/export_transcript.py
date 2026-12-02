#!/usr/bin/env python3
"""Chuyển transcript Claude Code (.jsonl) thành Markdown dễ đọc.

Giữ nguyên văn tin nhắn của user và câu trả lời của assistant; mỗi lệnh gọi tool
rút gọn còn một dòng; kết quả tool cắt ngắn. Bỏ phần suy nghĩ nội bộ (thinking)
và các bản ghi kỹ thuật (queue, snapshot...). Bản đầy đủ nhất vẫn là file .jsonl.

    python3 export_transcript.py raw/<session>.jsonl conversation.md [--tool-result-chars 400]
"""

from __future__ import annotations

import argparse
import json
import re
import sys

SYSTEM_TAG = re.compile(r"<(system-reminder|browser_instruction|ide_selection|ide_opened_file)>.*?</\1>", re.S)


def clean_user_text(text: str) -> str:
    return SYSTEM_TAG.sub("", text).strip()


def short(s: str, n: int) -> str:
    s = s.strip()
    return s if len(s) <= n else s[:n] + f" … [+{len(s) - n} ký tự]"


def tool_line(block: dict) -> str:
    name = block.get("name", "?")
    inp = block.get("input", {}) or {}
    desc = inp.get("description") or inp.get("file_path") or inp.get("pattern") or inp.get("query") or inp.get("url") or ""
    cmd = inp.get("command")
    line = f"- 🔧 `{name}`"
    if desc:
        line += f" — {short(str(desc), 160)}"
    if cmd and not desc:
        line += f" — `{short(str(cmd).splitlines()[0], 160)}`"
    return line


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jsonl")
    p.add_argument("out_md")
    p.add_argument("--tool-result-chars", type=int, default=400)
    p.add_argument("--stop-at-user-text", default=None,
                   help="dừng (không xuất) từ tin nhắn user đầu tiên chứa chuỗi này trở đi")
    args = p.parse_args()

    def is_stop(text: str) -> bool:
        return bool(args.stop_at_user_text) and args.stop_at_user_text in text

    out: list[str] = ["# Lịch sử hội thoại (xuất từ transcript Claude Code)\n"]
    n_user = n_asst = 0
    with open(args.jsonl, encoding="utf-8") as f:
        for raw in f:
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            typ = rec.get("type")
            ts = rec.get("timestamp", "")[:19].replace("T", " ")
            if args.stop_at_user_text and typ == "user":
                c = (rec.get("message") or {}).get("content")
                texts = [c] if isinstance(c, str) else [b.get("text", "") for b in (c or []) if b.get("type") == "text"]
                if any(is_stop(clean_user_text(t)) for t in texts):
                    break
            if typ == "summary" and rec.get("summary"):
                out.append(f"\n> **[Tóm tắt ngữ cảnh]** {rec['summary']}\n")
                continue
            att = rec.get("attachment")
            if typ == "attachment" and isinstance(att, dict) and att.get("type") == "queued_command":
                # Tin nhắn user gửi giữa lượt (khi assistant đang chạy tool).
                prompt = att.get("prompt")
                if isinstance(prompt, list):
                    prompt = "\n".join(x.get("text", "") for x in prompt if isinstance(x, dict))
                text = clean_user_text(str(prompt or ""))
                if text.startswith("<agent-message"):
                    m = re.match(r'<agent-message from="([^"]+)"', text)
                    out.append(f"\n> ⚙️ Tin nhắn từ subagent {m.group(1) if m else ''} · {ts} (nội dung đầy đủ trong raw/)\n")
                elif text.startswith("<task-notification>"):
                    m = re.search(r"<summary>(.*?)</summary>", text, re.S)
                    out.append(f"\n> ⚙️ Thông báo hệ thống (agent/tác vụ nền xong) · {ts}: {m.group(1).strip() if m else ''}\n")
                elif text:
                    n_user += 1
                    out.append(f"\n---\n\n## 👤 User (gửi giữa lượt) · {ts}\n\n{text}\n")
                continue
            msg = rec.get("message") or {}
            content = msg.get("content")
            if typ == "user":
                if isinstance(content, str):
                    text = clean_user_text(content)
                    if text:
                        n_user += 1
                        out.append(f"\n---\n\n## 👤 User · {ts}\n\n{text}\n")
                    continue
                for b in content or []:
                    if b.get("type") == "text":
                        text = clean_user_text(b.get("text", ""))
                        if text:
                            n_user += 1
                            out.append(f"\n---\n\n## 👤 User · {ts}\n\n{text}\n")
                    elif b.get("type") == "tool_result" and args.tool_result_chars > 0:
                        c = b.get("content")
                        if isinstance(c, list):
                            c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                        c = short(str(c or ""), args.tool_result_chars)
                        if c:
                            out.append("  <details><summary>kết quả</summary>\n\n```\n" + c + "\n```\n</details>\n")
            elif typ == "assistant":
                parts: list[str] = []
                for b in content or []:
                    if b.get("type") == "text" and b.get("text", "").strip():
                        parts.append(b["text"].strip())
                    elif b.get("type") == "tool_use":
                        parts.append(tool_line(b))
                if parts:
                    n_asst += 1
                    out.append(f"\n**🤖 Assistant · {ts}**\n\n" + "\n\n".join(parts) + "\n")

    text = "\n".join(out)
    # Bỏ ký tự điều khiển (NUL…) lẫn trong output tool, để file là text thuần.
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[export] {n_user} tin user, {n_asst} khối assistant → {args.out_md}")


if __name__ == "__main__":
    main()

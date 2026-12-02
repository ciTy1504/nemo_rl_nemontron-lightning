# Lịch sử hội thoại Claude Code (workspace CPT-SFT)

Session `7ff825ed-7412-4692-ae2d-70d204f2ad2f`, từ 2026-11-27 đến 2026-12-02. Xuất ngày 2026-12-02.

| Đường dẫn | Nội dung |
|---|---|
| `conversation.md` | Bản đọc được: mọi tin nhắn user (kể cả gửi giữa lượt) và trả lời của assistant nguyên văn; mỗi lệnh tool một dòng; kết quả tool cắt còn 400 ký tự; bỏ phần suy nghĩ nội bộ |
| `raw/7ff825ed-….jsonl` | Transcript gốc đầy đủ của Claude Code (định dạng máy đọc) |
| `raw/7ff825ed-…/subagents/` | Transcript của các subagent (survey, related work, note từng paper) |
| `raw/7ff825ed-…/tool-results/` | Kết quả tool dài được lưu riêng |
| `memory/` | Bộ nhớ dài hạn của Claude cho workspace này (`MEMORY.md` + từng mục) |
| `export_transcript.py` | Script tạo `conversation.md` từ file jsonl; chạy lại được |

**Lưu ý:**
- **Bản gốc có thông tin tài khoản.** `raw/*.jsonl` chứa email tài khoản và UUID tài khoản/tổ chức. `conversation.md` không có. Nếu server dùng chung với người khác, cân nhắc chỉ đẩy `conversation.md` và `memory/`.
- **Phạm vi:** đầy đủ tới hết lượt 14 (câu trả lời về thiết kế objective theo teacher và việc tải NeMo-RL). Lượt 15 (chuyển thư mục này vào `mopd_lightning/`) cố ý không đưa vào. Xuất lại bằng:
  `python3 export_transcript.py raw/<session>.jsonl conversation.md --stop-at-user-text "<đầu câu user muốn dừng>"`
- Trạng thái công việc đầy đủ: `CLAUDE_CPT-SFT_snapshot.md` (bản chụp `CLAUDE.md` của workspace CPT-SFT gốc ngày 2026-12-02; trên máy dev file gốc vẫn được cập nhật tiếp).

## Tiếp tục trên server

**Cách 1 (đơn giản):** mở Claude Code ở gốc repo này trên server, rồi bảo Claude đọc `session_history/CLAUDE_CPT-SFT_snapshot.md` (trạng thái, nhật ký từng lượt, việc tiếp theo) và `session_history/conversation.md` khi cần chi tiết. Có thể chép snapshot thành `CLAUDE.md` ở gốc repo để nó được nạp tự động.

**Cách 2 (resume đúng session):** Claude Code tìm session theo thư mục làm việc.
```bash
# Trên server, giả sử repo clone ở /home/<user>/mopd_lightning (chạy các lệnh dưới từ gốc repo)
ENC=$(echo /home/<user>/mopd_lightning | sed 's#[/.]#-#g')     # tên thư mục project mã hoá theo đường dẫn
mkdir -p ~/.claude/projects/$ENC
H="session_history"
cp "$H"/raw/7ff825ed-7412-4692-ae2d-70d204f2ad2f.jsonl ~/.claude/projects/$ENC/
cp -r "$H"/raw/7ff825ed-7412-4692-ae2d-70d204f2ad2f ~/.claude/projects/$ENC/
cp -r "$H"/memory ~/.claude/projects/$ENC/
cd /home/<user>/mopd_lightning && claude --resume 7ff825ed-7412-4692-ae2d-70d204f2ad2f
```
- **Đường dẫn trong transcript là Windows** (`c:\Users\admin\Desktop\CPT-SFT\…`). Sau khi resume, nhắc Claude rằng workspace đã chuyển sang repo `mopd_lightning` trên Linux (trước đây là `CPT-SFT/survey distillation/mopd_lightning/`).
- **Cách đặt tên thư mục project** có thể khác giữa các phiên bản Claude Code. Nếu `--resume` không thấy session, chạy `claude` một lần trong workspace rồi xem tên thư mục mới tạo trong `~/.claude/projects/`.

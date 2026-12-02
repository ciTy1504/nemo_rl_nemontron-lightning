# CLAUDE.md — CPT-SFT workspace

> **Quy tắc:** cập nhật file này **sau mỗi lượt chat** (mục Trạng thái, Nhật ký, Việc tiếp theo). Trả lời user bằng tiếng Việt.

## Hai nhánh công việc

### Nhánh 1 — Survey phương pháp training (`survey training/`)
- Mục tiêu: hiểu các phương pháp CPT/mid-training, SFT, RL, distillation.
- Repo khởi đầu: Megatron-Bridge (CPT, SFT) và NeMo-RL (RL), đã clone ở `survey training/repos/`.
- **Ưu tiên nguồn:** technical report của doanh nghiệp lớn hoặc paper train trên model lớn (frontier, MoE hàng trăm tỷ). User **không muốn** các bài chỉ thí nghiệm trên 8B/32B/35B/70B.
- File có sẵn từ trước: `MiMo-V2-Flash_tap-trung-RL_v2_1.pptx` (MOPD), `mimo-cyber-reward.html` (RL security với verl, ARVO, reward nhị phân).

### Nhánh 2 — Paper log CPT (`paper log/`)
- Pipeline `log_cpt_pipeline/`: log thô 11 định dạng → EVENT/FACTS → LLM rewrite (DeepSeek) → gate tất định C1–C6, C8 (C7 tắt). ~437K bài, ~1,01B token.
- `review_luong_log_cpt_ACL_EMNLP.md`: review ARR sơ bộ (Overall 2,0 hiện tại; thiếu downstream training).
- `batch_00036/`: 1 batch mẫu, chỉ có ingest (events + facts), IoT-23 Zeek, chưa có bài sinh ra.
- Ý tưởng của user: chèn data log vào mid-training của RedSage/MiST, post-training giống hệt, eval benchmark log; eval thêm MCQ để xem có tổng quát không.
- Mục tiêu venue: ACL/EMNLP (ARR), dự phòng NeurIPS D&B.

### Nhánh 3 — Survey distillation (`survey distillation/`)
- Nguồn giao việc: `Năm hướng nghiên cứu AILab.md` (kế hoạch AILab, cập nhật 30/11/2026). Năm hướng cùng xoay quanh một student 30B MoE (Nemotron 3.5 Lightning 30B-A3B) trên stack Megatron Bridge + NeMo RL.
- **User phụ trách mục 4 và 5:**
  - Mục 4 — On-policy distillation (teacher cùng gốc rẻ hơn RL ~10 lần; teacher khác họ bị chặn ở tokenizer).
  - Mục 5 — Cross-tokenizer distillation (các kết quả tốt ở ≥7B đều là on-policy, đều từ 2026).
- Các mục khác: 1 looped transformer, 2 RL trong môi trường mô phỏng, 3 Luồng Log CPT (trùng nhánh 2).

## Cấu trúc thư mục
```
CPT-SFT/
├── CLAUDE.md                         # file này
├── survey distillation/
│   ├── Năm hướng nghiên cứu AILab.md          # kế hoạch AILab; user làm mục 4, 5
│   ├── mopd_lightning/                        # src MOPD Lightning 30B-A3B trên NeMo-RL (README, configs, patch, scripts,
│   │                                          #   NeMo-RL/ tải sẵn, session_history/ = lịch sử hội thoại)
│   ├── KIEM_TRA_de_xuat_bo_sung.md            # kiểm danh sách đề xuất bổ sung
│   ├── 4_on-policy-distillation/              # 36 PDF + INDEX_4.md + notes/
│   └── 5_cross-tokenizer-distillation/        # 30 PDF + INDEX.md
├── survey training/
│   ├── repos/Megatron-Bridge, repos/NeMo-RL   # shallow clone 2026-11-27
│   ├── SURVEY_training_methods.md             # survey report lab lớn
│   └── REPO_NOTES_megatron-bridge_nemo-rl.md  # phân tích 2 repo
└── paper log/
    ├── log_cpt_pipeline/              # source code pipeline
    ├── batch_00036/                   # data mẫu
    ├── review_luong_log_cpt_ACL_EMNLP.md
    ├── RELATED_WORK_survey.md         # related work + kiểm chứng review
    ├── EXPERIMENT_PLAN.md             # đề xuất thí nghiệm
    └── related_repos/                 # clone RedSage, MiST, SuperLog, ...
```

## Ghi chú kỹ thuật đã phát hiện
- Batch mẫu: 9.541 segment, 394K event, 99,4% `zeek:conn`; ~93% event nhãn Malicious.
- **Lỗi parse nhãn IoT-23:** `CTU-IoT-Malware-1-1.conn.log` đưa `label`/`detailed_label` vào `fields` (vi phạm DESIGN §1); các file khác giữ header gộp `"tunnel_parents   label   detailed-label"` trong `label`, không tách; lẫn `benign`/`Benign`. Cần sửa trước khi export bản cuối và trước khi dựng benchmark held-out (rò rỉ nhãn).

- **Bẫy Megatron-Bridge (đã kiểm trong code):**
  - `training/config.py:2105`: WSD mà không đặt `scheduler.lr_wsd_decay_iters` thì nó = `lr_decay_iters` → cả run nằm trong pha decay, không có pha stable.
  - `recipes/qwen/h100/qwen3.py:28`: recipe Qwen3-8B trỏ `Qwen/Qwen3-8B` (instruct) → phải override model + tokenizer sang `Qwen3-8B-Base`.
  - Megatron-Bridge sắp gộp vào Megatron-LM (v0.8 là bản standalone cuối) → pin container + commit cho cả chuỗi thí nghiệm.
  - Submodule `3rdparty/Megatron-LM` rỗng trong bản clone → chưa kiểm chứng flag của `preprocess_data.py`.
- **NeMo-RL:** có GRPO/DAPO/GSPO/CISPO, on-policy distillation (cả MOPD), Router Replay cho MoE. Env reward tự viết phải đăng ký cả `register_env` lẫn `ACTOR_ENVIRONMENT_REGISTRY`.

## Trạng thái
- [x] Clone Megatron-Bridge, NeMo-RL
- [x] Survey phương pháp training → `survey training/SURVEY_training_methods.md` (499 dòng). Cần đối chiếu: arXiv ID DeepSeek-V4 (2606.19348) lệch ngày nộp; chi tiết post-training V4/Kimi K3 lấy từ nguồn thứ cấp; recipe ScaleRL viết từ trí nhớ.
- [x] Phân tích 2 repo NVIDIA → `survey training/REPO_NOTES_megatron-bridge_nemo-rl.md` (Megatron-Bridge `8dc14a30` v0.8.0; NeMo-RL `dfe2dcd7` v0.8.0). Chỗ đánh dấu [SUY RA] là config tự ghép, chưa chạy thử.
- [x] Related work → `paper log/RELATED_WORK_survey.md` (kiểm 31 claim của review; 7 arXiv ID đều đúng). Repo clone ở `paper log/related_repos/`: RedSage, SuperLog, AuditBench, CyberSOCEval_data, FoundationSec_cookbook, SecRL_ExCyTIn, PurpleLlama, athenabench. MiST không có code; Primus chỉ có HF.
- [x] EXPERIMENT_PLAN.md v2: baseline = rẽ nhánh từ `RedSage-Qwen3-8B-CFW`, mid-training Seed+replay (±Log), SFT/DPO công khai giống hệt.

## Phát hiện quan trọng từ related work
- **XekRung (Alibaba, arXiv 2605.00072, đã đọc PDF v2):** log thô nội bộ chỉ chuẩn hoá thành plain text (không rewrite); synthesis NL chỉ ở "Explanatory Annotation" cho artifact (PCAP dissection, eBPF, rule, disassembly…), không verify, không số token; log dùng dựng knowledge graph; eval 15 benchmark MCQ/CTI, không có task log. → Không claim "đầu tiên sinh NL từ telemetry"; claim = mở + log-centric 11 định dạng + verify tất định + ablation phần log + eval log thật.
- Limitation của MiST nói về **đánh giá** log/telemetry, không nói về data (review viết chưa chính xác).
- MiST chỉ release weights; RedSage chưa release config training và RedSage-Dump.
- "CPT" của SuperLog thực chất là SFT trên cặp QA.
- Benchmark log ưu tiên: AuditBench > CyberSOCEval Malware (MCQ nhiều đáp án) > ExCyTIn > Cyber Defense Benchmark (chỉ khi loại OTRF/Mordor) > held-out tự xây.

## Nhật ký
- **2026-11-27 (lượt 1):** Khảo sát folder. Clone 2 repo NVIDIA. Giao 3 agent: survey training, related work, phân tích repo. Phân tích batch mẫu (lỗi parse nhãn). Viết CLAUDE.md và nháp kế hoạch thí nghiệm.

- **2026-11-27 (lượt 1, tiếp):** 3 agent xong. Kiểm lại 2 bẫy Megatron-Bridge trong code (đúng). Cập nhật EXPERIMENT_PLAN v2 (baseline RedSage-CFW, XekRung, AuditBench, decontam OTRF/Mordor/DARPA).

- **2026-11-27 (lượt 2):** User hỏi XekRung có synthesis từ log không. Đọc PDF v2: chỉ có annotation NL cho artifact (PCAP/eBPF…), log thô không rewrite, không verify, không eval log. Cập nhật EXPERIMENT_PLAN + RELATED_WORK.

- **2026-11-30 (lượt 3):** User được giao survey mục 4 (on-policy distillation) và 5 (cross-tokenizer distillation) trong `Năm hướng nghiên cứu AILab.md`. Tạo `survey distillation/`, chuyển file từ `survey training/` sang.

- **2026-11-30 (lượt 4):** Tạo 2 folder con mục 4, 5. Kiểm 23 arXiv ID trong tài liệu AILab (đều đúng). Tìm thêm bài nền tảng (GKD, MiniLLM, ULD, DSKD, MultiLevelOT, CDM, FuseLLM, TokAlign, VocAgnoLM), report lab lớn dùng OPD (Qwen3, MiMo-V2-Flash, GLM-5, Nemotron 3 Ultra, Kimi K3, Nemotron 3.5 Super/Lightning), bài 2026 bổ sung. Tải PDF, viết INDEX.md mỗi folder (tiền tố A/B/C/D). Không có PDF: MCW-KD, SeDi (chỉ AAAI), ByteDistill (chưa công bố).

- **2026-11-30 (lượt 5):** Kiểm 2 danh sách đề xuất bổ sung (user dán) → `survey distillation/KIEM_TRA_de_xuat_bo_sung.md`. 23/23 arXiv ID có thật; sai tên 2603.05433 (thực là CRISP); link FVT sai; "CT-OPD/DVCA" không xác nhận được; 5 bài trùng. Sửa link MCW-KD (40619, không phải 41114) và thêm SeDi (40637) vào INDEX mục 5. Tìm thêm CAST (2610.13257).

- **2026-11-30 (lượt 6):** Tải thêm 16 PDF (mục 4: D06–D17; mục 5: D05–D07, B08) → mục 4 có 36 PDF, mục 5 có 27 PDF. Cập nhật 2 INDEX. User yêu cầu mỗi paper mục 4 một note md (gap, method, kết quả, ablation, nhận xét khách quan) → 7 agent chạy song song, ghi vào `4_on-policy-distillation/notes/`. Brief chung ở scratchpad `NOTE_BRIEF.md`.

- **2026-11-30 (lượt 7):** Kiểm CoT2Align (ID đúng 2502.16806, không phải 2501.07063) và FVT (ID đúng 2402.09977, tiêu đề user dán sai). Nhận diện 5 PDF user tự tải ở gốc `survey distillation/`: chuyển SeDi, MCW-KD, ByteDistill vào mục 5 (D08–D10); `3045_…` là ULD bản TMLR (trùng B01); `2402.13030v2.pdf` là bài vật lý (sai, gõ nhầm từ 2402.12030). User đã đổi tên INDEX mục 4 thành `INDEX_4.md`.
- **2026-11-30 (lượt 8):** User bảo xoá file không dùng → đã xoá `2402.13030v2.pdf` (sai bài) và `3045_…` (ULD TMLR trùng B01). Không tải CoT2Align. 2/7 agent note mục 4 xong (report lab lớn; survey + scaling). Đã kiểm text gốc: Qwen3 Table 21 (74,4/1.800 vs 67,6/17.920, trên Qwen3-8B) và Kimi K3 "nine expert models" (3 domain × 3 effort).
- **Lệch giữa tài liệu AILab mục 4 và paper (gom từ note):**
  - "OPD rẻ hơn SFT 9–30 lần" là số của blog TML, không có trong report Qwen3; so sánh OPD vs RL của Qwen3 làm trên Qwen3-8B, teacher lớn hơn nhiều, không tính chi phí teacher.
  - Qwen3 không nói chiều KL hay dạng PG (AILab §4.1 xếp vào "reverse KL dạng PG/GRPO").
  - A03 khuyến nghị **thêm** reference KL để ổn định, ngược với "giữ reference KL = 0" ở AILab §4.5; "entropy sụp" không có trong A03 (nguồn ở A02).
  - Report MiMo không có so sánh định lượng với merge/Cascade RL; các số 0,937/0,882/0,857/0,775 thuộc paper MOPD 2606.30406.
  - Kimi K3: "top-k không hơn" chỉ là một câu định tính → bằng chứng ngược chiều (yếu) với giả thuyết E4.
  - **Đính chính #7 (MOPD là cách gộp mặc định) bị thách thức:** chỉ A01 (1 run, 30B-A3B, merge chưa tune) ủng hộ. D03, D04, D01 (≤9B) thấy TA/TIES merge hoặc SFT trên rollout lọc ngang/hơn MOPD; D04: MOPD tốn 14,8–23,1× GPU-giờ SFT (đã kiểm); D01: TIES 52,29 > joint MOPD 49,02 (đã kiểm). D02: MOPD > Mixed RL nhưng mất OOD 2,5–16% và task ghép kém 18–24%. → Đề xuất: MOPD là "ứng viên chính", E6 bắt buộc so với merge có quét hệ số + SFT rollout lọc + Mix-RL, ≥2 seed, eval OOD và task ghép.
  - A07 "+19,8%" là setting multi-task toán+ALFWorld (34,8→41,7); single-task chỉ 40,7→41,7 (đã kiểm). "Lệch tokenizer" ở A07 thực chất là lệch template/special token.
  - A04: sampled-token ≈ top-k khi k≥4 → thêm bằng chứng ngược E4. A04 §3.3 "reverse distillation" → rủi ro E1: OPD với S0 làm teacher có thể kéo mất lợi ích cyber.
  - AILab §4.5 "MOPD tự báo cáo chỉ chạy một run": paper không viết câu này; đúng hơn là không báo số seed.

## Việc tiếp theo
- **2026-11-30 (lượt 9):** 7/7 nhóm note mục 4 xong (36 note). Phát hiện: **Lightning không có stage MOPD** (C06 §3.6, đã kiểm) — đã sửa INDEX_4 (trước ghi sai). D07 không phải TCOD → tải TCOD thật (D18, 2604.24005), nhờ agent viết note. D06 (GLM-4.5-Air 106B MoE): top-K RKL làm sụp, teacher DeepSeek-V4-Flash khác tokenizer qua offline ST vẫn +2,6–4,6 (đã kiểm). Đề xuất "DeepSeek làm discriminator kiểu GAD" không khả thi theo paper. Viết `notes/00_TONG_HOP.md` (bảng 37 paper, bằng chứng theo E0–E6, 17 đính chính cho tài liệu AILab mục 4, việc trước E0).
- Note TCOD (D18) xong → mục 4 đủ **37/37 note** + `00_TONG_HOP.md`.
- **2026-12-01 (lượt 10):** User đã đọc tới A06. Viết báo cáo PDF gửi nhóm trước họp cho A01, A04, A05, A06 (bỏ 2 survey A02, A03) → `C:\Users\admin\Downloads\BaoCao_OPD_A01-A04-A05-A06.pdf` (11 trang; nguồn HTML ở scratchpad `report_opd/report.html`, render bằng Edge headless). Gồm: 5 điểm chính, bảng tổng quan, mỗi paper 2 trang, bảng đối chiếu tài liệu AILab, đề xuất E0–E5, 3 câu hỏi cho họp.
- **2026-12-02 (lượt 11):** User hỏi hạ tầng train MOPD cho Lightning 30B, không muốn dùng HF. Kiểm code NeMo-RL `dfe2dcd7`: paper A01 không có code, nhưng NeMo-RL có MOPD đầy đủ (`adv_estimator: opd`, `on_policy_distillation.teacher_model_by_agent_name` = dict agent/taskset → checkpoint, số teacher tuỳ ý, mỗi sample đúng 1 teacher; bắt buộc async GRPO + NeMo Gym). Teacher non-colocated, mỗi teacher 1 Ray cluster riêng (`teacher_worker_group.py`). **Student** nạp thẳng Megatron qua `policy.pretrained_checkpoint {format: megatron_bridge|megatron_lm}`; **teacher bị `cfg.pop("pretrained_checkpoint")` (dòng 208)** → chỉ nạp từ `model_name` dạng HF local, convert sang Megatron 1 lần, cache ở `NRL_MEGATRON_CHECKPOINT_DIR`. Muốn teacher nạp Megatron trực tiếp phải patch nhỏ. Có guide `docs/guides/models/nemotron/nemotron-3.5-lightning.md` (RLVR 86 node GB200) và recipe `dapo-nanov3.5-30BA3B-4n8g-*` (H100, 2 train + 2 gen).
- **2026-12-02 (lượt 12):** Dựng src MOPD ở `survey distillation/mopd_lightning/` (README = báo cáo tài nguyên/folder/cách chạy). 5 config (base, smoke A 4 node tự distill, smoke B 5 node 2 teacher qua symlink, smoke C 4 node nạp Megatron + thư mục config-only, template `mopd_kb`), patch teacher nạp checkpoint Megatron (`detect_megatron_checkpoint`, áp sạch trên `dfe2dcd7`), script setup/model/data/tag_domain/launch (ray.sub)/check_smoke (TensorBoard + driver.log). Đã init submodule Gym (`9e2e5d0a`) trong clone NeMo-RL. Đã kiểm local: config resolve bằng `load_config` của NeMo-RL, data script với example.jsonl thật, check_smoke trên log giả. **Chưa chạy GPU.** Phát hiện: runtime async GRPO không log `teacher_model_unique` (chỉ Single-Controller) → smoke B đọc dòng `[teacher_logprob] group=` trong driver.log; data Gym phải có `agent_ref.name`.
- **2026-12-02 (lượt 13–14):** User hỏi vì sao code ngắn (vì dùng MOPD có sẵn ~15K dòng của NeMo-RL). Sau đó yêu cầu: (1) README mô tả rõ thuật toán hiện tại + sửa đổi dự kiến (chưa sửa); (2) KL cấu hình được **theo từng teacher, loại tuỳ ý** (không giới hạn FKL/RKL/JSD), có default; (3) objective token vs sequence nên là tham số; (4) không tải model; tải src NeMo-RL vào folder + xuất lịch sử hội thoại để đẩy lên server.
  - Đọc code: MOPD = reverse KL sampled-token, mức token (γ=0), `global_token_mean`, ICE-POP; full-vocab chỉ `reverse_kl`; đường `run_distillation.py` có `kl_type forward|reverse|mixed` (mixed ≠ JSD) nhưng 1 teacher, không Gym. → README §1A (thuật toán, có dòng code) + §1B (đánh giá 5 điểm, thiết kế `default_objective`/`objective_overrides` với registry divergence mở, `support`, `horizon: token|reward_to_go|turn`, `weight`, `domain_token_mean`; nơi phải sửa code; thử nghiệm E4).
  - Máy dev không GPU, ổ C còn ~17 GB → không chạy smoke được. Unit test NeMo-RL không chạy trên Windows (`fcntl`). README §4.1b ghi lệnh chạy test trên server.
  - Đã clone NeMo-RL `dfe2dcd7` + 4 submodule vào `mopd_lightning/NeMo-RL/` (841 MB, chưa patch, file text LF); `env.sh` mặc định trỏ vào đó.
  - Xuất lịch sử: `session_history/` (raw jsonl + subagents + memory + `conversation.md` từ `export_transcript.py`).
- **2026-12-02 (lượt 15):** Chuyển `session_history/` vào `survey distillation/mopd_lightning/session_history/`; xuất lại tới hết lượt 14 (thêm `--stop-at-user-text`, raw jsonl cũng cắt tại đó), không gồm lượt 15.
- **2026-12-02 (lượt 16):** User đã tách `mopd_lightning` thành `_1` (mọi thứ trừ `NeMo-RL/3rdparty`), `_2` (Gym), `_3` (Automodel, Megatron-Bridge, TensorRT-LLM) để zip; nay muốn push git → đã ghép lại `mopd_lightning/` (873 MB), xoá `_2`, `_3` rỗng. Megatron-LM mất 274 file test (đường dẫn dài) → `git checkout -- .` với `core.longpaths true`. NeMo-RL + 4 submodule đều `git status` sạch, đúng commit. CPT-SFT chưa phải git repo; NeMo-RL bên trong là repo lồng → nên `git submodule add`.
- Tiếp theo (trên server): kiểm `git status` NeMo-RL, chạy unit test OPD, smoke A→B→C, báo `check.log`; nếu user duyệt thiết kế §1B thì viết code objective theo teacher; báo cáo tương tự cho các bài user đọc tiếp (A07…); làm mục 5 (30 PDF) khi user yêu cầu; mở model card HF Lightning (tokenizer, template, license).
- Đáng đọc trước: Nemotron 3.5 Super/Lightning report (2610.38095), là report của chính student AILab.
- User xác nhận: baseline RedSage-CFW? hyperparameter mid-training theo RedSage hay MiST? ngân sách GPU? có chạy cặp xác nhận ở MoE lớn không?
- Sửa lỗi parse nhãn IoT-23 trong adapter zeek; dedup MinHash; tách token văn xuôi/metadata.
- Đối chiếu các mục [chưa kiểm chứng] trong 2 file survey trước khi trích vào paper/slide.

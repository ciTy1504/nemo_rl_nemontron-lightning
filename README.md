# MOPD cho Nemotron 3.5 Lightning 30B-A3B — src và hướng dẫn chạy

Bộ src này chạy **Multi-Teacher On-Policy Distillation (MOPD)** theo paper A01 (2606.30406) trên stack NeMo-RL + Megatron. Student mặc định là `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.

**Không tự viết thuật toán.** Mình dùng bản MOPD có sẵn trong NeMo-RL v0.8.0 (commit `dfe2dcd7`); NVIDIA dùng chính bản này cho Nemotron 3 Ultra. Bộ src chỉ thêm bốn thứ:
- config cho Lightning;
- một patch nhỏ để teacher nạp thẳng checkpoint Megatron;
- script dựng data theo domain;
- ba bước smoke test có kiểm tự động.

**Luôn chạy smoke A → B → C trước khi chạy thật.** Cả ba đều là tự distill (teacher = student cùng weights), nên tín hiệu OPD phải gần 0. Nếu không gần 0 là có lỗi luồng.

---

## 1. Luồng MOPD trong NeMo-RL

```
                  ┌──────────────────────── Slurm job (ray.sub) ────────────────────────┐
 data jsonl ──►   │ NeMo Gym (CPU, head node): chạy agent / môi trường theo agent_ref.name │
 (agent_ref.name  │        │ prompt                                ▲ reward (chỉ để log)   │
  = domain)       │        ▼                                       │                        │
                  │ vLLM (student, đóng băng)  ── rollout ──►  Collector                    │
                  │   node "generation"                          │  định tuyến theo domain  │
                  │                                              ▼                          │
                  │                          Teacher 1 … Teacher K (Megatron, chỉ prefill)  │
                  │                          mỗi checkpoint khác nhau = 1 node riêng         │
                  │                                              │ log π_teacher(token)      │
                  │                                              ▼                          │
                  │ Student (Megatron, train)   Â_t = sg[log π_T − log π_S], clip ±5         │
                  │   node "train"              loss REINFORCE + ICE-POP, KL reference = 0   │
                  │        └──── refit weights mới sang vLLM sau mỗi bước ────────────┘     │
                  └──────────────────────────────────────────────────────────────────────┘
```

- **Advantage của GRPO được thay** bằng khoảng cách log-prob teacher − student trên đúng token student đã sinh (sampled-token reverse KL), qua `grpo.adv_estimator.name: opd`.
- **Mỗi rollout được chấm bởi đúng một teacher**, chọn theo `agent_ref.name` của dòng data. Không lấy trung bình nhiều teacher.
- **Token tool/môi trường** bị loss mask loại ra; chỉ token assistant được tính.
- **Reward của môi trường** vẫn được tính và log, nhưng không đi vào advantage.

## 1A. Thuật toán hiện tại, đọc từ code (NeMo-RL `dfe2dcd7`, chưa sửa gì)

Ký hiệu: $x$ là prompt; $y\sim\pi_\theta$ là rollout của student; $s_t=(x,y_{<t})$ là prefix; $d(x)$ là domain lấy từ `agent_ref.name`; $\pi_{T_d}$ là teacher của domain đó.

| Bước | Công thức | Code |
|---|---|---|
| Rollout | $y\sim\pi_\theta^{\text{vLLM}}$, temperature 1 | vLLM, NeMo Gym |
| Teacher chấm | $\ell^T_t=\log\pi_{T_d}(y_t\mid s_t)$: **một số cho mỗi token**, chỉ trên token student đã sinh, không có top-k | `trajectory_collector.py` → `teacher_worker_group.py` |
| Advantage | $\hat A_t=\mathrm{sg}\big[\ell^T_t-\log\pi_\theta^{\text{old}}(y_t\mid s_t)\big]$, rồi clip về $[-5,5]$ (config của mình, theo A01) | `advantage_estimator.py:802–828` |
| Loss | $\mathcal L=-\frac{1}{N_{\text{tok}}}\sum_{b,t} m_{b,t}\, g_{b,t}\,\hat A_{b,t}\,\log\pi_\theta(y_{b,t}\mid s_{b,t})$ | `loss_functions.py`, `ClippedPGLossFn` với `disable_ppo_ratio: true` |

Giải thích các ký hiệu trong loss:
- $m$: loss mask, chỉ token assistant (token tool và môi trường bằng 0).
- $g$: cổng ICE-POP. $g=1$ khi tỉ lệ $\pi_\theta^{\text{train}}/\pi^{\text{vLLM}}$ nằm trong $[0{,}2;5]$, ngoài khoảng đó thì token bị bỏ. Cổng này sửa độ lệch giữa vLLM và Megatron và độ trễ một bước của async.
- Ngoài ra, chuỗi có sai số logprob giữa train và inference vượt `seq_logprob_error_threshold = 2` bị loại cả chuỗi.
- $N_{\text{tok}}$: tổng số token hợp lệ của **cả global batch** (`normalization: global_token_mean`).

**Ý nghĩa toán học.** Với prefix $s_t$ cố định:
$$\mathbb E_{y_t\sim\pi_\theta}\big[\nabla\log\pi_\theta(y_t)\,(\log\pi_T-\log\pi_\theta)(y_t)\big]=-\nabla_\theta\,\mathrm{KL}\big(\pi_\theta(\cdot\mid s_t)\,\|\,\pi_T(\cdot\mid s_t)\big).$$

Từ đó suy ra năm tính chất của objective hiện tại:
1. **Divergence:** chỉ có **reverse KL** (mode-seeking), cho mọi domain và mọi teacher. Không có tham số đổi.
2. **Ước lượng:** Monte Carlo **một mẫu** (token student vừa sinh). Gradient không bias tại mỗi prefix nhưng phương sai cao. Teacher chỉ "nhận xét" token student đã chọn; nó không trực tiếp đẩy xác suất lên những token teacher thích mà student không sinh ra.
3. **Mức token, không phải sequence.** Mỗi token chỉ nhận phần thưởng của chính nó; phần thưởng các token sau không được cộng dồn về (tương đương $\gamma=0$). Phân phối prefix được coi là cố định, nên objective là $\sum_t\mathbb E_{s_t}[\mathrm{KL}_t]$, không phải $\mathrm{KL}\big(\pi_\theta(y\mid x)\,\|\,\pi_T(y\mid x)\big)$ trên cả chuỗi. Gradient mức chuỗi sẽ dùng reward-to-go $\sum_{t'\ge t}(\log\pi_T-\log\pi_\theta)(y_{t'})$, như MiniLLM (B02).
4. **Gộp loss theo token toàn batch:** mỗi token nặng như nhau, nên chuỗi dài và domain có rollout dài chiếm phần lớn gradient.
5. **Không có trọng số theo domain hay teacher:** mức đóng góp của mỗi domain bằng tỉ lệ **token** của nó, không phải tỉ lệ prompt trong data.

**Các mảnh có sẵn trong NeMo-RL nhưng chưa nối với MOPD:**
- **Đường distill một teacher** (`run_distillation.py`, `DistillationLossFn`, `loss_functions.py:2077`):
  - Có `kl_type: forward | reverse | mixed` trên top-k logits của teacher.
  - `mixed` là $\lambda\,\mathrm{FKL}+(1-\lambda)\,\mathrm{RKL}$, **không phải JSD** (JSD đo qua phân phối trộn $M$).
  - Đường này chỉ có một teacher, không qua NeMo Gym và agent.
- **MOPD full-vocab** (`on_policy_distillation.full`): `divergence: Literal["reverse_kl"]`, tức chỉ có reverse KL; chỉ chạy trên runtime Single-Controller.
- **Normalization khác:** `sequence_mean`, `group_token_mean` có sẵn trong `ClippedPGLossConfig`.

## 1B. Đánh giá objective và các sửa đổi dự kiến (CHƯA làm, mới là thiết kế)

### Objective hiện tại có hợp lý không
- **Hợp lý cho đúng setting của A01:** teacher cùng gốc, KL ban đầu thấp (~0,04). Chỉ cần một số mỗi token, rẻ, ổn định; NVIDIA đã dùng ở quy mô production (Nemotron 3 Ultra).
- **Không nên bê nguyên cho AILab**, vì năm điểm:
  1. **Divergence cố định.** Mọi domain đều bị kéo về mode của teacher. Domain cần chắc chắn (khai thác, viết code exploit) hợp với mode-seeking. Domain cần phủ nhiều khả năng (liệt kê giả thuyết khi điều tra SOC, giải thích, báo cáo) có thể hợp với divergence phủ mode hơn. GKD (B01) đo được: **divergence tốt nhất phụ thuộc task**; đi từ FKL sang RKL làm giảm đa dạng (Self-BLEU tăng). EOPD (D16): reverse KL làm student mất token entropy cao (6,8% so với 18,5% của teacher); cộng FKL top-16 ở vị trí teacher entropy cao giúp ích.
  2. **Một mẫu mỗi token** giới hạn loại divergence dùng được. FKL, JSD và các divergence khác cần phân phối teacher (top-k hoặc full) tại mỗi vị trí. Chỉ reverse KL ước lượng được sạch từ một token. Ước lượng FKL từ một mẫu cần trọng số $\pi_T/\pi_\theta$, phương sai rất lớn.
  3. **Mức token ($\gamma=0$) không gán trách nhiệm theo chuỗi.** Với agent dài (E3), một lệnh sai ở turn đầu làm hỏng cả trajectory nhưng chỉ bị phạt theo log-ratio của chính token đó. Ngược lại, $\gamma=0$ cho phương sai thấp nhất. Cần là tham số, không phải hằng số.
  4. **Thiên lệch độ dài:** `global_token_mean` để trajectory CTF/SOC dài lấn át domain trả lời ngắn.
  5. **Không cân được domain:** muốn domain nào nặng hơn thì hiện chỉ có cách đổi tỉ lệ data.

### Thiết kế đề xuất: objective cấu hình được theo từng teacher
Mặc định giữ đúng hành vi hiện tại (reverse KL, sampled-token, mức token), nên run cũ không đổi.

```yaml
on_policy_distillation:
  teacher_model_by_agent_name: {pentest_agent: ..., soc_agent: ..., ctf_agent: ...}
  default_objective:              # áp cho mọi teacher không override
    divergence: reverse_kl        # tên trong registry (dưới)
    divergence_kwargs: {}         # vd {beta: 0.5} cho generalized_jsd
    support: sampled              # sampled | topk | full
    topk: 64                      # dùng khi support = topk
    horizon: token                # token | reward_to_go | turn
    gamma: 1.0                    # dùng khi horizon != token
    weight: 1.0                   # trọng số của domain trong loss
  objective_overrides:            # theo alias (tên agent)
    soc_agent:  {divergence: generalized_jsd, divergence_kwargs: {beta: 0.5}, support: topk}
    ctf_agent:  {horizon: turn, gamma: 0.95}
loss_fn:
  normalization: global_token_mean  # thêm "domain_token_mean": chuẩn hoá trong từng domain rồi nhân weight
```

**Registry divergence: mở, không giới hạn ở ba loại.** Mỗi divergence là một hàm $D(p_S,p_T)$ trên phân phối tại một vị trí (top-k cộng một bucket "phần còn lại"), kèm khai báo những support nào hợp lệ. Dự kiến đăng ký sẵn:

| Tên | Công thức / nguồn | Support hợp lệ |
|---|---|---|
| `reverse_kl` (mặc định) | $\mathrm{KL}(p_S\|p_T)$, như hiện tại | sampled, topk, full |
| `forward_kl` | $\mathrm{KL}(p_T\|p_S)$, phủ mode | topk, full |
| `generalized_jsd` | JSD($\beta$) của GKD (B01): $\beta\to0$ giống FKL, $\beta\to1$ giống RKL | topk, full |
| `mixed_kl` | $\lambda\,\mathrm{FKL}+(1-\lambda)\,\mathrm{RKL}$ (như `DistillationLossFn`) | topk, full |
| `skew_kl` / `skew_rkl` | KL tới phân phối trộn $\alpha p_T+(1-\alpha)p_S$ (DistiLLM) | topk, full |
| `tvd` | Total variation | topk, full |
| `entropy_adaptive` | RKL ở mọi token, cộng FKL top-k khi entropy teacher > $\tau$ (EOPD, D16) | topk |
| *(thêm mới)* | Đăng ký hàm vào registry, khai support | — |

Khi config chọn tổ hợp không hợp lệ (ví dụ `forward_kl` với `support: sampled`), hệ thống từ chối ngay lúc setup, không âm thầm đổi.

**Horizon:**
- `token`: như hiện tại.
- `reward_to_go`: $\hat A_t=\sum_{t'\ge t}\gamma^{t'-t} r_{t'}$, với $r=\log\pi_T-\log\pi_\theta$. Chỉ áp cho reverse KL sampled (dạng policy gradient). Với `topk`/`full`, loss là divergence trực tiếp tại từng vị trí nên không có reward-to-go; ghi rõ điều này trong tài liệu.
- `turn`: cộng dồn trong phạm vi một turn của agent, không tràn sang turn sau. Dành cho E3.

**Nơi phải sửa trong code (ước lượng, chưa viết):**
1. **Teacher trả thêm top-k** logprob và index cho alias có `support: topk`. Payload khoảng $k\times8$ byte mỗi token. Tận dụng đường top-k sẵn có của `run_distillation.py` và kênh TransferQueue.
2. **Loss hỗn hợp:** hàng có `support: sampled` đi nhánh policy gradient hiện tại; hàng `topk`/`full` đi nhánh divergence trực tiếp (như `DistillationLossFn`). Cộng theo `weight` của domain trong cùng microbatch.
3. **Advantage estimator OPD:** thêm `horizon` và `gamma`, cần biên turn từ NeMo Gym.
4. **Normalization `domain_token_mean`.**
5. **Metric theo từng teacher:** gap, giá trị divergence, entropy student/teacher, tỉ lệ token bị ICE-POP loại.
6. **Validation config** (tổ hợp hợp lệ) và unit test cho từng divergence (so với công thức đóng trên phân phối nhỏ).

**Thử nghiệm để quyết định giữ hay bỏ (gắn với E4):** với mỗi domain, so mặc định (RKL sampled) với một hai lựa chọn khác, cùng compute, ≥2 seed. Đo:
- điểm của domain;
- pass@k và độ đa dạng (bổ sung cho pass@1);
- entropy;
- tổng chi phí payload.

Bằng chứng hiện có còn trái chiều:
- **Phía top-k:** A01 và A04 thấy top-k không hơn sampled khi teacher cùng gốc; D06 thấy top-K RKL làm sụp ở 106B.
- **Phía chọn divergence:** GKD và EOPD thấy chọn divergence đúng thì có lợi.

## 2. Tài nguyên

Giả định node 8× H100 80 GB, chia sẻ filesystem giữa các node. Nếu chạy GB200 (4 GPU/node), xem §8.

### 2.1 GPU theo từng stage

| Stage | Config | Train (Megatron) | Generation (vLLM) | Teacher | **Tổng node** |
|---|---|---|---|---|---|
| Smoke A | `smoke_a_selfdistill.yaml` | 2 node, EP=8 | 1 node, TP=4 (2 engine) | 1 (Lightning) | **4** |
| Smoke B | `smoke_b_two_teachers.yaml` | 2 | 1 | 2 (hai đường dẫn, cùng weights) | **5** |
| Smoke C | `smoke_c_megatron_ckpt.yaml` | 2 | 1 | 1 (checkpoint Megatron) | **4** |
| Chạy thật, 2 KB | `mopd_kb.yaml` | 2, TP=2, EP=8 | 2 | 2 | **6** |
| Chạy thật, 3 KB | `mopd_kb.yaml` + thêm 1 dòng | 2 | 2 | 3 | **7** |

**Công thức:** tổng node = node train + node vLLM + số checkpoint teacher khác nhau.
- **Mỗi teacher một node.** Code tạo cho mỗi teacher một cụm Ray riêng, không chia GPU với policy (vì teacher bị gọi liên tục khi đang thu rollout).
- **Nhiều domain trỏ cùng một checkpoint** thì dùng chung một node (`deduplicate_shared_teacher_checkpoints`).
- **Số GPU train phải chia hết cho EP=8,** nên node train giữ ở 2 hoặc 4.

### 2.2 Ước tính bộ nhớ (chưa đo trên máy thật)

| Thành phần | Mỗi GPU (ước tính) | Ghi chú |
|---|---|---|
| Weights BF16 toàn model | ~60 GB tổng | 30B tham số × 2 byte |
| Student train, EP=8 trên 16 GPU | ~45–55 GB | Expert chia 8 phần; distributed optimizer chia state fp32 (12 byte/tham số) theo DP; activation checkpointing bật |
| Teacher, EP=8 trên 8 GPU | ~10 GB weights | Dư nhiều. Một node là đơn vị cấp phát của NeMo-RL; tài liệu không nói có cho hai teacher dùng chung node hay không |
| vLLM, TP=4 | 15 GB weights + KV cache | `gpu_memory_utilization: 0.7` (smoke), 0.8 (thật) |

Recipe gốc dùng cùng bố cục: `dapo-nanov3.5-30BA3B-4n8g-megatron-*` (Lightning, 2 node train EP=8 + 2 node vLLM TP=4, H100, seq 9216). Đó là căn cứ cho cấu hình smoke.

### 2.3 Đĩa (trên filesystem chia sẻ)

| Thứ | Dung lượng | Khi nào |
|---|---|---|
| Lightning HF | ~60 GB | Tải **một lần** (`01_prepare_model.sh`) |
| Cache Megatron convert từ HF | ~60 GB | Smoke A tạo một lần, mọi lần sau dùng lại |
| Mỗi checkpoint chạy thật | ~60 GB nếu chỉ weights; **~400 GB** nếu có optimizer (fp32 master + 2 moment) | Theo `save_period`. Ước tính, chưa đo |
| Container `.sqsh` | vài chục GB | Build một lần |

### 2.4 Thời gian
Mỗi smoke chạy 5 bước, `SLURM_TIME=02:00:00` là dư. Lần đầu (smoke A) tốn thêm thời gian convert HF → Megatron. Thời gian cụ thể chưa đo.

## 3. Cấu trúc thư mục

```
mopd_lightning/
├── README.md                         # file này
├── env.sh                            # MỌI đường dẫn + biến môi trường (sửa khối "CẦN SỬA")
├── VENDORED.md                       # nguồn và commit của mọi source bên thứ ba
├── NeMo-RL/                          # NeMo-RL vendored (file thường, không còn .git): dfe2dcd7 + Megatron-Bridge
│                                     # ae0a1b0, Megatron-LM e0a4bfe, Automodel b916107, Gym 9e2e5d0a
│                                     # CHƯA áp patch; 00_setup.sh áp trên server
├── session_history/                  # lịch sử hội thoại Claude Code (conversation.md, raw jsonl, memory)
├── configs/                          # 00_setup.sh copy vào NeMo-RL/examples/configs/recipes/llm/ailab_mopd/
│   ├── mopd_lightning_base.yaml      # config chung: loss, Megatron, vLLM, NeMo Gym, bảng định tuyến
│   ├── smoke_a_selfdistill.yaml      # 4 node, kiểm luồng cơ bản + tạo cache Megatron
│   ├── smoke_b_two_teachers.yaml     # 5 node, kiểm định tuyến 2 domain → 2 teacher
│   ├── smoke_c_megatron_ckpt.yaml    # 4 node, kiểm luồng không cần weights HF (cần patch)
│   └── mopd_kb.yaml                  # TEMPLATE chạy thật: SFT-ref ← KB1/KB2(/KB3)
├── patches/
│   └── teacher_megatron_ckpt.patch   # teacher nạp thẳng checkpoint Megatron (§7)
└── scripts/
    ├── 00_setup.sh                   # kiểm NeMo-RL vendored đủ, áp patch, cài config
    ├── 01_prepare_model.sh           # tải Lightning 1 lần, dựng thư mục config-only + symlink
    ├── 02_make_smoke_data.py         # data smoke từ example.jsonl của Gym, gắn agent_ref
    ├── tag_domain.py                 # data thật: gắn domain cho từng file, trộn theo tỉ lệ
    ├── launch.sh                     # nộp stage lên Slurm qua ray.sub
    └── check_smoke.py                # đọc TensorBoard + driver.log, in PASS/FAIL
```

Kết quả mỗi lần chạy nằm ở `$WORK_DIR/runs/<stage>_<thời gian>/`, gồm:
- `driver.log`: log driver, kèm log actor do Ray chuyển về;
- `check.log`: kết quả kiểm của smoke;
- `logs/`: TensorBoard;
- `ckpt/`: checkpoint;
- `slurm-*.out`, `ray_logs/`.

## 4. Chuẩn bị (làm một lần)

### 4.1 NeMo-RL (vendored sẵn trong `NeMo-RL/`)
NeMo-RL và 4 submodule nằm thẳng trong repo này dưới dạng file thường; nguồn và commit ghi ở `VENDORED.md`. Clone repo là có đủ, không cần `--recursive` hay kéo submodule. `env.sh` mặc định trỏ `NEMO_RL_DIR` vào `NeMo-RL/`.
```bash
git clone https://github.com/ciTy1504/nemo_rl_nemontron-lightning.git mopd_lightning
cd mopd_lightning && git status --short     # phải trống trước khi chạy 00_setup.sh
```
Sau `00_setup.sh`, `git status` sẽ báo `NeMo-RL/nemo_rl/models/policy/teacher_worker_group.py` bị sửa (patch). Đó là thay đổi có chủ đích.

Megatron-Bridge sắp được gộp vào Megatron-LM, nên hãy giữ nguyên bản vendored này và container cho cả chuỗi thí nghiệm.

### 4.1b Unit test OPD của NeMo-RL (trên server, trước smoke)
Không chạy được trên Windows: code import `fcntl`, module chỉ có trên Unix. Trên server (Linux, CPU đủ):
```bash
cd $NEMO_RL_DIR
uv run --group test pytest tests/unit/algorithms/test_opd.py tests/unit/algorithms/test_opd_full.py \
  tests/unit/models/policy/test_teacher_worker_group.py -q
uv run --group test pytest tests/unit/algorithms/test_advantage_estimator.py -k "opd or tropd" -q
```
Chạy cả trước và sau khi áp patch (`00_setup.sh`), để chắc patch không làm hỏng test sẵn có.

### 4.2 Sửa `env.sh`
Sửa khối `CẦN SỬA`: `NEMO_RL_DIR`, `WORK_DIR`, `CONTAINER`, `SLURM_ACCOUNT`, `SLURM_PARTITION`, và đường dẫn checkpoint SFT-ref/KB (chỉ cần khi chạy thật).

### 4.3 Cài đặt, tải model, tạo data
```bash
cd /shared/ailab/mopd_lightning
bash scripts/00_setup.sh                      # submodule + patch + copy config
export HF_TOKEN=...                           # nếu repo HF yêu cầu chấp nhận license
bash scripts/01_prepare_model.sh              # tải ~60 GB, đúng một lần
source env.sh && python3 scripts/02_make_smoke_data.py   # 128 dòng train, 8 dòng val
```

### 4.4 Container
Build image NeMo-RL x86 từ checkout đã áp patch, bake sẵn venv của NeMo Gym để job không phải cài lúc khởi động:
```bash
cd $NEMO_RL_DIR
docker buildx build --platform linux/amd64 -f docker/Dockerfile --target release \
  --build-context nemo-rl=. \
  --build-arg SKIP_SGLANG_BUILD=1 --build-arg SKIP_TRTLLM_BUILD=1 \
  --build-arg NEMO_GYM_PREFETCH_CONFIGS="examples/configs/recipes/llm/mopd-qwen3-1.7b-3n8g-megatron-pack.yaml" \
  -t <registry>/nemo-rl:ailab-mopd --push .
enroot import -o /shared/ailab/containers/nemo-rl-ailab-mopd.sqsh docker://<registry>/nemo-rl:ailab-mopd
```
- **Config prefetch:** dùng recipe MOPD gốc của NeMo-RL vì nó có sẵn `math_with_judge` và `mcqa` (hai môi trường smoke) và không phụ thuộc biến môi trường. Khi có môi trường cyber, thêm config của chúng vào `NEMO_GYM_PREFETCH_CONFIGS`.
- **Patch và code mount:** patch nằm trong `nemo_rl/`; `launch.sh` mount `$NEMO_RL_DIR` vào container và chạy `uv run` từ đó, như hướng dẫn `docs/cluster.md`.
- **Patch chỉ chạy ở phía driver:** nó dựng config teacher trong `TeacherWorkerGroup`; worker Megatron nhận config đó và dùng đường `pretrained_checkpoint` có sẵn. Vì vậy driver chạy code đã mount là đủ. An toàn nhất vẫn là build image sau khi chạy `00_setup.sh`.

## 5. Smoke test (chạy theo thứ tự)

```bash
bash scripts/launch.sh smoke_a    # xong thì: cat $WORK_DIR/runs/smoke_a_*/check.log
bash scripts/launch.sh smoke_b
bash scripts/launch.sh smoke_c
```
`launch.sh` kiểm điều kiện trước khi nộp job (đã cài config, có model, có data, đã áp patch, có cache Megatron cho C). Với smoke, sau khi train xong job tự chạy `check_smoke.py` trên head node.

| Smoke | Kiểm cái gì | Điều kiện PASS |
|---|---|---|
| **A** | Toàn luồng: Gym → vLLM → teacher → advantage OPD → train → refit. Convert HF → Megatron một lần | Đủ 5 bước; loss, gap hữu hạn; \|median loss\| < 0,05; \|median gap teacher−student\| < 0,05; median `token_mult_prob_error` < 1,1 |
| **B** | Hai domain đi đúng hai nhóm teacher riêng | Như A + `driver.log` có `[teacher_logprob] group=math_with_judge_simple_agent` **và** `group=mcqa_simple_agent` |
| **C** | Student và teacher nạp checkpoint Megatron; `policy.model_name` là thư mục **không có weights** | Như A + `driver.log` có `[OPD] Teacher '…': loading Megatron checkpoint … (format=megatron_bridge)` |

**Nguồn của các ngưỡng:**
- Ngưỡng loss và `token_mult_prob_error` lấy từ test suite MOPD của NeMo-RL (`tests/test_suites/llm/mopd-qwen3-1.7b-3n8g-megatron-pack.sh`).
- `token_mult_prob_error` đo độ lệch xác suất giữa vLLM và Megatron. Lớn hơn 1,1 thường do lệch numerics, ví dụ cache Mamba của vLLM; config đã đặt `mamba_ssm_cache_dtype: float32` theo recipe Lightning.

**Vì sao smoke B đọc log thay vì metric:** runtime async GRPO (runtime mặc định ở đây, cũng là runtime NVIDIA dùng cho Ultra và Lightning) không log `teacher_model_unique`; chỉ runtime Single-Controller có. Collector của runtime async in một dòng `[teacher_logprob] group=<alias>` cho mỗi lần gọi teacher, và `check_smoke.py` đếm số alias khác nhau trong các dòng đó.

**Nếu FAIL:**
- **Thiếu tag:** `check_smoke.py` in danh sách tag hiện có; đối chiếu tên metric.
- **Lỗi agent:** `strict_agent_name_match: true` sẽ báo lỗi khi `agent_ref.name` trong data không có trong bảng định tuyến.
- **Gap lớn ở smoke C nhưng A thì không:** nghi việc nạp checkpoint Megatron có lớp MTP trong khi teacher chạy `mtp_num_layers: 0`. Xem log nạp checkpoint.
- **Kiểm lại thủ công:**
  ```bash
  srun -N1 --container-image=$CONTAINER --container-mounts=$WORK_DIR:$WORK_DIR,$NEMO_RL_DIR:$NEMO_RL_DIR,$MOPD_SRC_DIR:$MOPD_SRC_DIR \
    bash -c "cd $NEMO_RL_DIR && uv run --no-sync python $MOPD_SRC_DIR/scripts/check_smoke.py --stage smoke_a --run-dir <RUN_DIR>"
  ```

## 6. Chạy thật

### 6.1 Định nghĩa domain expert (số lượng tuỳ ý)
Một domain gồm ba thứ cùng tên:

1. **Một agent NeMo Gym.** Agent là môi trường cyber của domain đó, khai trong `env.nemo_gym.config_paths`.
2. **Data có `agent_ref.name` = tên agent.** Dùng `tag_domain.py`:
   ```bash
   python3 scripts/tag_domain.py \
     --domain pentest.jsonl:pentest_agent:0.35 \
     --domain soc.jsonl:soc_agent:0.35 \
     --domain ctf.jsonl:ctf_agent:0.30 \
     --total 60000 --out $WORK_DIR/data/mopd_train.jsonl
   ```
   Sau đó đặt `MOPD_TRAIN_JSONL` / `MOPD_VAL_JSONL` trong `env.sh` trỏ tới file mới.
3. **Một dòng trong bảng định tuyến** của `mopd_kb.yaml`:
   ```yaml
   on_policy_distillation:
     teacher_model_by_agent_name:
       pentest_agent: ${oc.env:KB1_CKPT}
       soc_agent:     ${oc.env:KB2_CKPT}
       ctf_agent:     ${oc.env:KB3_CKPT}
     default_teacher_alias: pentest_agent
     strict_agent_name_match: true
   ```

Hiện `mopd_kb.yaml` dùng `math_with_judge` và `mcqa` làm chỗ giữ cho hai domain. Hãy thay bằng agent cyber.

### 6.2 Chạy
```bash
NODES=7 bash scripts/launch.sh mopd_kb cluster.num_nodes=7     # 3 teacher
```
Override Hydra bất kỳ thêm sau tên stage, ví dụ `grpo.max_num_steps=50`.

### 6.3 Thông số khởi đầu và cần dò

| Thông số | Giá trị trong template | Căn cứ |
|---|---|---|
| Rollout mỗi prompt | n = 1 | A01; MOPD của Nemotron 3 Ultra |
| Prompt mỗi bước | 256 | A01 dùng 2.048; giảm cho cụm nhỏ |
| Clip advantage | ±5 | A01 |
| LR | 1e-6, hằng số, warmup 10 bước | Recipe Lightning trên H100 |
| Độ dài tối đa | 16.384 token | A01 dùng 32K (math/IF) và 64K (SWE). 32K trên 2 node train có thể thiếu bộ nhớ; tăng node train hoặc CP |
| Song song train | TP=2, EP=8, SP | Điểm khởi đầu; chạy 20–50 bước thử để dò |
| Tỉ lệ domain | tuỳ data | A01: Math : IF : SWE = 0,35 : 0,35 : 0,30 |

### 6.4 Metric cần theo dõi
- **`on_policy_distillation/teacher_student_logprob_gap_mean`:** khoảng cách ban đầu và tốc độ giảm. Ở A01, teacher cùng gốc có KL ban đầu 0,04 và chạy ổn; teacher khác gốc có 0,19 và làm hỏng run. KB cùng gốc SFT-ref nên rơi vào loại đầu; nếu gap ban đầu > 0,1 thì dừng lại kiểm.
- **Độ dài response, entropy:** A04 thấy run sụp ở 10–15K token với toán một lượt.
- **Điểm benchmark từng domain theo checkpoint:** runtime async có validation qua `grpo.val_period`.

### 6.5 Tuỳ chọn có sẵn trong NeMo-RL, chưa bật
- **TROPD:** `grpo.adv_estimator.proximal_teacher_alpha` (0,1], mặc định 1. Giới hạn advantage âm khi teacher và student lệch mạnh lúc đầu.
- **Full-vocab:** `on_policy_distillation.full.enabled`, reverse KL chính xác trên cả từ vựng. Chỉ chạy trên runtime Single-Controller; patch ở §7 chưa phủ trường hợp này.

## 7. Patch `teacher_megatron_ckpt.patch`

**Vấn đề.** Ở NeMo-RL v0.8.0, `nemo_rl/models/policy/teacher_worker_group.py` (dòng 208) xoá `pretrained_checkpoint` khỏi config của teacher. Teacher vì thế chỉ nạp được từ `model_name` dạng HF, convert sang Megatron một lần rồi cache. Student thì đã nạp được checkpoint Megatron qua `checkpointing.pretrained_checkpoint`.

**Patch làm gì (một file, khoảng 50 dòng thêm):**
- Khi đường dẫn teacher trong bảng định tuyến là checkpoint Megatron, đặt `pretrained_checkpoint` cho teacher đó.
  - `megatron_bridge`: có `run_config.yaml` ở thư mục đó hoặc trong `iter_*/`. Đây là dạng checkpoint NeMo-RL `step_N/policy/weights` và Megatron-Bridge.
  - `megatron_lm`: có `latest_checkpointed_iteration.txt` hoặc `metadata.json`.
- Khi đó `model_name` của teacher lấy theo `policy.model_name` của student, và chỉ được đọc để lấy config kiến trúc và tokenizer. Teacher và student vì vậy phải cùng họ kiến trúc; với KB cùng gốc thì luôn thoả.
- Đường dẫn HF vẫn chạy như bản gốc.
- In một dòng log để smoke C kiểm.

**Đã kiểm:** `git apply --check` sạch trên `dfe2dcd7`; file sau patch compile được; hàm nhận dạng đã chạy thử 6 trường hợp (HF, bridge root, bridge iter, Megatron-LM root, Megatron-LM iter, không tồn tại) và cho kết quả đúng.

**Chưa kiểm:** chạy trên GPU (smoke C làm việc này); full-vocab `teacher_payload: hidden_states` (student nạp LM head của teacher từ checkpoint, đường này chưa đọc).

**Gỡ patch:** từ gốc repo, `git apply -R --directory=NeMo-RL patches/teacher_megatron_ckpt.patch` (hoặc `git checkout -- NeMo-RL/nemo_rl/models/policy/teacher_worker_group.py`).

## 8. Chạy trên GB200 (4 GPU/node)
- `cluster.gpus_per_node: 4`; `generation.colocated.resources.gpus_per_node: 4`.
- `non_colocated_teachers.default_teacher_cfg.gpus_per_node: 4`.
- `GPUS_PER_NODE=4` và `--gres=gpu:4` trong `launch.sh`.
- Container aarch64: `--platform linux/arm64`.
- Số node train tăng gấp đôi để giữ 16 GPU.
- Recipe Lightning gốc (`examples/nemo_gym/nemotron-3.5-lightning/rlvr.yaml`) là tham chiếu cho GB200.

## 9. Đã kiểm và chưa kiểm

| | Trạng thái |
|---|---|
| 4 config nạp và resolve bằng `load_config` của NeMo-RL (đúng node, song song, bảng định tuyến, checkpoint) | ✔ kiểm trên máy dev |
| Patch áp sạch, hàm nhận dạng checkpoint đúng | ✔ |
| `02_make_smoke_data.py` với `example.jsonl` thật của Gym (commit `9e2e5d0a`) | ✔ 128 dòng, đủ `agent_ref` |
| `tag_domain.py` (tỉ lệ, chặn ghi đè nhầm) | ✔ |
| `check_smoke.py` trên log TensorBoard giả (trường hợp PASS và FAIL) | ✔ |
| `bash -n` các script shell | ✔ |
| Unit test OPD của NeMo-RL | ✘ không chạy được trên Windows (`fcntl` chỉ có trên Unix). Chạy trên server theo §4.1b |
| Chạy trên GPU, bộ nhớ có vừa không, thời gian | ✘ chưa chạy (máy dev không có GPU). Đây là việc của smoke A–C |
| Objective cấu hình theo teacher (§1B) | ✘ mới là thiết kế, chưa viết code |
| Parser `nano_v3` của vLLM với `enable_thinking: false` | ✘ lấy theo recipe Lightning, chưa chạy thử |
| Student và teacher cùng convert một model trong smoke A (đồng thời) | ✘ recipe tham chiếu của NeMo-RL cũng làm vậy; nếu lỗi convert thì chạy lại, cache chỉ được đánh dấu xong khi hoàn tất |
| Song song và độ dài trong `mopd_kb.yaml` | ✘ điểm khởi đầu, cần dò |

## 10. Nguồn đối chiếu trong NeMo-RL (`dfe2dcd7`)
- `docs/about/algorithms/mopd.md`: tài liệu MOPD.
- `examples/configs/recipes/llm/mopd-qwen3-1.7b-3n8g-megatron-pack.yaml`: recipe MOPD tham chiếu (loss, Gym).
- `examples/configs/recipes/llm/dapo-nanov3.5-30BA3B-4n8g-megatron-vllm-noncolocated-*.yaml`: Lightning trên H100.
- `examples/nemo_gym/nemotron-3.5-lightning/rlvr.yaml`: Lightning RLVR, parser và vLLM.
- `examples/nemo_gym/nemotron-3-ultra/mopd.yaml`: MOPD production (n = 1, 5 teacher).
- `nemo_rl/models/policy/teacher_worker_group.py`, `nemo_rl/algorithms/opd.py`: teacher và định tuyến.
- `tests/test_suites/llm/mopd-*.sh`: ngưỡng kiểm smoke.

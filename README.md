# Project 02 — PEFT for Multiple-choice QA

Fine-tune **Llama-3.2-1B-Instruct** bằng PEFT cho bài toán **Multiple-choice QA**. Model chọn đáp án đúng **và sinh lời giải thích** trên 2 domain (y khoa, toán). Thêm 1 adapter chat tiếng Việt (SFT riêng):

| Task | Dataset | Lựa chọn | Output |
|---|---|---|---|
| **MedQA** | MedMCQA | A–D | đáp án + giải thích |
| **MathQA** | MathInstruct (phần trắc nghiệm) | A–E | lời giải từng bước + đáp án |
| **Chat** | Vietnamese-Multi-turn-Chat-Alpaca | – | hội thoại nhiều lượt tiếng Việt |

Có so sánh 3 phương pháp PEFT: **LoRA**, **QLoRA** và **TinyLoRA**, theo các tiêu chí số tham số train, VRAM, thời gian và accuracy.

Train trên **Colab T4**, sau đó tải adapter về **inference local** (GPU 4 GB). 1 base model nạp cả 3 adapter và được serve bằng **FastAPI**, router chọn adapter. Monitor bằng **Prometheus + Grafana**.

## Cấu trúc

```
Project02-PEFT-MQQA/
├── README.md
├── requirements.txt
├── docs/
│   ├── 01_problem.md      # Bài toán, dataset, prompt, PEFT, metric
│   ├── 02_plan.md         # Roadmap & checklist
│   └── 03_experiments.md  # Nhật ký thí nghiệm
├── data/                  # parquet tải từ HF (không commit)
│   ├── medmcqa/           # train / validation / test
│   ├── mathinstruct/      # train
│   └── chat/              # train
├── notebooks/             # 00 smoke test → 06 so sánh PEFT (chạy trên Colab)
├── src/                   # dùng chung cho Colab và local
│   ├── medqa/             # data.py, evaluate.py
│   ├── mathqa/            # data.py, evaluate.py
│   ├── chat/              # data.py, evaluate.py
│   └── common.py          # dựng prompt, sinh chữ, vòng lặp chấm MCQ
├── tests/                 # python -m tests.test_eval
├── configs/               # hyperparams LoRA / QLoRA / TinyLoRA
├── monitor/               # Prometheus + Grafana (docker compose)
└── outputs/               # adapters/{medqa,mathqa,chat}, logs (không commit)
```

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

> bitsandbytes (QLoRA) cần GPU NVIDIA nên hãy train trên Colab, Kaggle hoặc WSL. `meta-llama/Llama-3.2-1B-Instruct` là gated model: phải xin quyền trên HF rồi đặt `HF_TOKEN` qua biến môi trường. Không ghi token vào code hay notebook.

## Chạy

TODO: thêm lệnh train / evaluate khi có code trong `src/`.

## Kết quả

Xem [docs/03_experiments.md](docs/03_experiments.md).

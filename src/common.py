"""Phần dùng chung cho các task: dựng prompt, sinh chữ và vòng lặp chấm trắc nghiệm."""

import hashlib
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import StoppingCriteria, StoppingCriteriaList

# Template Llama 3.2 tự chèn ngày hiện tại. Cố định để prompt không đổi giữa các lần chạy.
DATE_STRING = "23 Dec 2026"
EVAL_VERSION = 2


def render_prompt(tokenizer, messages):
    """Đổi messages thành chuỗi theo chat template, dừng ngay trước câu trả lời."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, date_string=DATE_STRING)


class StopOnAnswer(StoppingCriteria):
    """Chỉ tìm đáp án trong token mới, không đọc đề hoặc ví dụ ở system prompt."""

    def __init__(self, tokenizer, prompt_length, parse_answer):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.parse_answer = parse_answer

    def __call__(self, input_ids, scores, **kwargs):
        # Kết luận chỉ dài vài token. Đọc phần đuôi để tránh giải mã lại cả lời giải.
        start = max(self.prompt_length, input_ids.shape[1] - 16)
        tails = self.tokenizer.batch_decode(input_ids[:, start:], skip_special_tokens=True)
        return torch.tensor([self.parse_answer(t) is not None for t in tails],
                            dtype=torch.bool, device=input_ids.device)


def generate(model, tokenizer, prompt, max_new_tokens, *, stop_on_answer=None):
    """Sinh greedy. Trả về (phần chữ mới, số token mới)."""
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    prompt_length = inputs["input_ids"].shape[1]
    stops = StoppingCriteriaList()
    if stop_on_answer is not None:
        stops.append(StopOnAnswer(tokenizer, prompt_length, stop_on_answer))
    output = model.generate(
        **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id, stopping_criteria=stops,
    )
    new_ids = output[0, prompt_length:]
    return tokenizer.decode(new_ids, skip_special_tokens=True), len(new_ids)


def eval_config(model, tokenizer, task, *, checkpoint_id=None, **options):
    """Nhận diện lần chấm để tránh trộn điểm giữa các lần chạy trên Colab."""
    config = getattr(model, "config", None)
    adapters = []
    if getattr(model, "peft_config", None):
        if not checkpoint_id:
            raise ValueError("Khi chấm adapter, cần truyền checkpoint_id riêng cho từng checkpoint.")
        active = model.active_adapters
        adapters = active() if callable(active) else active

    # Lưu dấu nhận diện thay vì lặp toàn bộ template và cấu hình ở mỗi dòng JSONL.
    settings = {
        "template": getattr(tokenizer, "chat_template", None),
        "quantization": str(getattr(config, "quantization_config", None)),
        "dtype": str(getattr(model, "dtype", None)),
        "generation": str(getattr(model, "generation_config", None)),
    }
    encoded = json.dumps(settings, sort_keys=True).encode()
    return {
        "version": EVAL_VERSION, "task": task, "date": DATE_STRING,
        "model": getattr(model, "name_or_path", None),
        "revision": getattr(config, "_commit_hash", None),
        "tokenizer": getattr(tokenizer, "name_or_path", None),
        "adapters": adapters, "checkpoint_id": checkpoint_id,
        "settings": hashlib.sha256(encoded).hexdigest(), **options,
    }


def score_mcq(predict, prompts, golds, out_path, *, config):
    """Ghi từng câu vào out_path (JSONL). Chạy lại cùng file sẽ chấm tiếp từ câu còn thiếu.

    Mỗi model hoặc adapter phải dùng một out_path riêng.
    """
    if not prompts or len(prompts) != len(golds):
        raise ValueError("Cần ít nhất một câu hỏi và đúng một nhãn cho mỗi câu.")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            results = [json.loads(line) for line in f]
    for i, row in enumerate(results):
        if row.get("config") != config or "tokens" not in row:
            raise ValueError(f"{out_path} dùng cấu hình khác hoặc định dạng cũ. Hãy dùng tên file mới.")
        if i >= len(prompts) or row["prompt"] != prompts[i] or row["gold"] != golds[i]:
            raise ValueError(f"{out_path} khác đề hoặc nhãn ở dòng {i + 1}. Hãy dùng tên file mới.")

    for i in tqdm(range(len(results), len(prompts))):
        pred, text, n_tokens = predict(prompts[i])
        result = {"prompt": prompts[i], "gold": golds[i], "pred": pred, "text": text,
                  "tokens": n_tokens, "config": config}
        # Đóng file sau mỗi câu để Drive giữ được kết quả khi Colab ngắt.
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        results.append(result)

    correct = sum(r["pred"] == r["gold"] for r in results)
    return {"correct": correct, "total": len(results), "accuracy": correct / len(results),
            "unparsed": sum(r["pred"] is None for r in results)}

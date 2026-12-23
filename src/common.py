"""Phần dùng chung cho các task: dựng prompt, sinh chữ và vòng lặp chấm trắc nghiệm."""

import json
from pathlib import Path

from tqdm.auto import tqdm

# Template Llama 3.2 tự chèn ngày hiện tại. Cố định để prompt không đổi giữa các lần chạy.
DATE_STRING = "23 Dec 2026"


def render_prompt(tokenizer, messages):
    """Đổi messages thành chuỗi theo chat template, dừng ngay trước câu trả lời."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, date_string=DATE_STRING)


def generate(model, tokenizer, prompt, max_new_tokens):
    """Sinh greedy. Trả về (phần chữ mới, số token mới)."""
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_ids = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True), len(new_ids)


def score_mcq(predict, prompts, golds, out_path):
    """Ghi từng câu vào out_path (JSONL). Chạy lại cùng file sẽ chấm tiếp từ câu còn thiếu.

    Mỗi model hoặc adapter phải dùng một out_path riêng.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            results = [json.loads(line) for line in f]
    if [r["prompt"] for r in results] != prompts[:len(results)]:
        raise ValueError(f"{out_path} thuộc tập hoặc prompt khác. Hãy dùng tên file mới.")

    for i in tqdm(range(len(results), len(prompts))):
        pred, text, _ = predict(prompts[i])
        result = {"prompt": prompts[i], "gold": golds[i], "pred": pred, "text": text}
        # Đóng file sau mỗi câu để Drive giữ được kết quả khi Colab ngắt.
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        results.append(result)

    correct = sum(r["pred"] == r["gold"] for r in results)
    return {"correct": correct, "total": len(results), "accuracy": correct / len(results),
            "unparsed": sum(r["pred"] is None for r in results)}

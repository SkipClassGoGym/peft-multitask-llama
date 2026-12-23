"""Math: model sinh lời giải, đọc "The answer is X" ở cuối, rồi tính accuracy."""

import re

import torch

from src.common import generate, render_prompt, score_mcq
from src.mathqa.data import build_prompt, gold_answer


def parse_answer(text):
    """Chỉ đọc kết luận cuối lời giải. None tính là sai khi đo accuracy."""
    match = re.search(r"\bThe answer is\s+(?:\(([A-E])\)|([A-E]))\.?\s*\Z", text, re.I)
    return (match[1] or match[2]).upper() if match else None


@torch.inference_mode()
def predict(model, tokenizer, messages, *, max_new_tokens=384):
    """Hỏi một câu, trả về (đáp án, lời giải, số token sinh thêm). messages chỉ chứa đề bài."""
    model.eval()
    text, n_tokens = generate(model, tokenizer, render_prompt(tokenizer, messages), max_new_tokens)
    return parse_answer(text), text, n_tokens


def evaluate(model, tokenizer, df, out_path):
    """Chấm cả tập."""
    rows = df.to_dict("records")
    return score_mcq(lambda prompt: predict(model, tokenizer, prompt),
                     [build_prompt(r) for r in rows], [gold_answer(r) for r in rows], out_path)

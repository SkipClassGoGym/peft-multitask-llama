"""Math: model sinh lời giải, đọc "The answer is X" ở cuối, rồi tính accuracy."""

import re

import torch

from src.common import eval_config, generate, render_prompt, score_mcq
from src.mathqa.data import build_prompt, gold_answer

# Trần sinh cho Math. Đề test dài nhất 256 token, cộng 768 vừa đủ 1.024.
MAX_NEW_TOKENS = 768


def parse_answer(text):
    """Chỉ đọc kết luận cuối lời giải. None tính là sai khi đo accuracy."""
    # Một số mẫu AQuA viết dính số cuối với kết luận, ví dụ "23/35The answer is A".
    match = re.search(r"(?:\b|(?<=\d))The answer is\s+(?:\(([A-E])\)|([A-E]))\.?\s*\Z", text, re.I)
    return (match[1] or match[2]).upper() if match else None


@torch.inference_mode()
def predict(model, tokenizer, messages, *, max_new_tokens=MAX_NEW_TOKENS):
    """Hỏi một câu, trả về (đáp án, lời giải, số token sinh thêm). messages chỉ chứa đề bài."""
    model.eval()
    text, n_tokens = generate(model, tokenizer, render_prompt(tokenizer, messages),
                              max_new_tokens, stop_on_answer=parse_answer)
    return parse_answer(text), text, n_tokens


def evaluate(model, tokenizer, df, out_path, *, checkpoint_id=None, max_new_tokens=MAX_NEW_TOKENS):
    """Chấm cả tập."""
    rows = df.to_dict("records")
    config = eval_config(model, tokenizer, "mathqa", checkpoint_id=checkpoint_id,
                         decoding="greedy", max_new_tokens=max_new_tokens, stop_on_answer=True)
    return score_mcq(lambda prompt: predict(model, tokenizer, prompt, max_new_tokens=max_new_tokens),
                     [build_prompt(r) for r in rows], [gold_answer(r) for r in rows], out_path,
                     config=config)

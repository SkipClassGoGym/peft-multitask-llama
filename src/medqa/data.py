"""MedMCQA: prompt, câu trả lời chuẩn và đáp án."""

from numbers import Integral

import pandas as pd

SYSTEM_PROMPT = "You are a medical expert. Select the correct answer from the provided options, then give a concise and medically accurate explanation."


def build_prompt(row):
    """Phần đưa vào model, không có đáp án."""
    question = (
        f"Choose the correct option for the following question.\nQuestion: {row['question']}\n"
        f"A. {row['opa']}\nB. {row['opb']}\nC. {row['opc']}\nD. {row['opd']}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def build_completion(row):
    """Câu trả lời để train: đáp án trước, giải thích sau nếu có."""
    answer = f"Answer: {gold_answer(row)}"
    if pd.notna(row["exp"]) and row["exp"]:
        answer += f"\nExplanation: {row['exp']}"
    return [{"role": "assistant", "content": answer}]


def gold_answer(row):
    cop = row["cop"]
    # Test gốc có cop = -1. Python sẽ đọc nhầm thành chữ D nếu dùng trực tiếp.
    if isinstance(cop, bool) or not isinstance(cop, Integral) or not 0 <= cop <= 3:
        raise ValueError(f"MedMCQA cần cop từ 0 đến 3, nhận {cop!r}. Kiểm tra file split.")
    return "ABCD"[cop]

"""Math AQuA CoT: prompt, lời giải chuẩn và đáp án."""

SYSTEM_PROMPT = 'You are a mathematics expert. Solve the problem step by step and end your response with "The answer is X", where X is the correct option letter.'


def build_prompt(row):
    """Phần đưa vào model, không có lời giải."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["instruction"]}]


def build_completion(row):
    """Câu trả lời để train: lời giải trước, "The answer is X" ở cuối."""
    return [{"role": "assistant", "content": row["output"]}]


def gold_answer(row):
    return row["answer"]

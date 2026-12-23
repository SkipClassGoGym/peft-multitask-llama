"""MedMCQA: model chọn A–D theo logit sau "Answer:", rồi tính accuracy."""

import torch

from src.common import eval_config, generate, render_prompt, score_mcq
from src.medqa.data import build_prompt, gold_answer


def _best_option(model, tokenizer, prompt):
    # "Answer: A" có khoảng trắng trước A. Kiểm tra ngay trong ngữ cảnh thật.
    prefix = prompt + "Answer:"
    inputs = tokenizer(prefix, add_special_tokens=False, return_tensors="pt").to(model.device)
    prefix_ids = inputs["input_ids"][0].tolist()
    option_ids = []
    for letter in "ABCD":
        ids = tokenizer.encode(prefix + " " + letter, add_special_tokens=False)
        if ids[:-1] != prefix_ids:
            raise ValueError(f"Expected exactly one extra token for {letter} after Answer:")
        option_ids.append(ids[-1])
    if len(set(option_ids)) != 4:
        raise ValueError("A-D must have distinct token IDs")

    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
    scores = logits[0, -1, option_ids]
    return "ABCD"[scores.argmax().item()]


@torch.inference_mode()
def predict(model, tokenizer, messages, *, explain=False, max_new_tokens=384):
    """Hỏi một câu, trả về (đáp án, nội dung, số token sinh thêm). messages chỉ chứa đề bài."""
    model.eval()
    prompt = render_prompt(tokenizer, messages)
    answer = _best_option(model, tokenizer, prompt)
    text = f"Answer: {answer}"
    if not explain:
        return answer, text, 0
    text += "\nExplanation:"
    explanation, n_tokens = generate(model, tokenizer, prompt + text, max_new_tokens)
    return answer, text + explanation, n_tokens


def evaluate(model, tokenizer, df, out_path, *, checkpoint_id=None):
    """Chấm cả tập."""
    rows = df.to_dict("records")
    config = eval_config(model, tokenizer, "medqa", checkpoint_id=checkpoint_id,
                         decoding="logits_ABCD")
    return score_mcq(lambda prompt: predict(model, tokenizer, prompt),
                     [build_prompt(r) for r in rows], [gold_answer(r) for r in rows], out_path,
                     config=config)

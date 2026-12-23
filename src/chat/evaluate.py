"""Chat: loss và perplexity trên các token assistant."""

import math

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from src.chat.data import tokenize_chat


@torch.inference_mode()
def evaluate(model, tokenizer, df):
    """Trung bình cross-entropy trên mọi token assistant của cả tập. Không cắt hội thoại dài."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for row in tqdm(df.to_dict("records")):
        ids, labels = tokenize_chat(tokenizer, row)
        ids = torch.tensor([ids], device=model.device)
        labels = torch.tensor(labels, device=model.device)
        # Logit tại vị trí t dự đoán token t+1. Chỉ tính logit ở chỗ cần chấm để đỡ VRAM.
        positions = (labels[1:] != -100).nonzero().squeeze(1)
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0]
        total_loss += F.cross_entropy(logits.float(), labels[positions + 1], reduction="sum").item()
        total_tokens += len(positions)
    loss = total_loss / total_tokens
    return {"loss": loss, "ppl": math.exp(loss), "tokens": total_tokens, "conversations": len(df)}

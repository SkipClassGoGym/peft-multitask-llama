"""Chat tiếng Việt: dựng hội thoại và gán label cho các lượt assistant."""

from src.common import DATE_STRING

SYSTEM_PROMPT = "Bạn là một trợ lý AI thân thiện và hữu ích, luôn trả lời bằng tiếng Việt rõ ràng, tự nhiên và phù hợp với ngữ cảnh hội thoại."


def build_messages(row):
    """Cả hội thoại, gồm system và mọi lượt user, assistant."""
    roles = {"human": "user", "gpt": "assistant"}
    return [{"role": "system", "content": SYSTEM_PROMPT}] + [
        {"role": roles[t["from"]], "content": t["value"]} for t in row["conversations"]]


def tokenize_chat(tokenizer, row):
    """Trả về (input_ids, labels). Chỉ chấm nội dung assistant và <|eot_id|> kết thúc lượt."""
    messages = build_messages(row)
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, date_string=DATE_STRING)
    header = tokenizer.encode(
        "<|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")

    labels = [-100] * len(ids)
    turns = 0
    for i in range(len(ids)):
        if ids[i:i + len(header)] == header:
            start = i + len(header)
            end = ids.index(eot, start) + 1
            labels[start:end] = ids[start:end]
            turns += 1
    if turns != sum(m["role"] == "assistant" for m in messages):
        raise ValueError("Số lượt assistant trong token không khớp hội thoại gốc")
    return ids, labels

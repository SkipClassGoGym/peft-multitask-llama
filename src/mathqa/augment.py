"""Tạo bản A–D từ AQuA train. Đề, thứ tự A–D, lời giải và nhãn giữ nguyên."""

import re

SOURCE = "data/CoT/aqua_rat.json"
MARKER = "Answer Choices:"
LABEL = re.compile(r"\(([A-E])\)")
FINAL = re.compile(r"The answer is\s+([A-E])\.?\s*\Z")

# Lọc thận trọng vì bỏ E có thể làm đổi nghĩa đề hoặc lời giải.
DEPENDS_ON_CHOICES = re.compile(
    r"\bE\b|(?<!multi-)\b(?:options?|choices?|alternatives?)\b"
    r"|\b(?:last|final|fifth|5th|five|5)\s+answers?\b"
    r"|\bnone\b|\b(?:all|both|any|each)\s+(?:of\s+)?(?:the\s+)?(?:above|below|these)\b",
    re.IGNORECASE,
)


def without_e(row):
    """Trả về instruction mới, hoặc None nếu không đủ điều kiện tạo bản sao."""
    if row.answer not in ("A", "B", "C", "D"):
        return None
    conclusion = FINAL.search(row.output)
    if not conclusion or conclusion[1] != row.answer:
        return None

    question, marker, choices = row.instruction.partition(MARKER)
    if not marker or MARKER in choices or question.strip() != row.question:
        return None
    # Một công thức như P(E) trong lựa chọn cũng tạo ra "(E)". Bỏ qua nếu mơ hồ.
    parts = LABEL.split(choices)
    if parts[0].strip() or parts[1::2] != list("ABCDE"):
        return None
    options = [text.strip() for text in parts[2::2]]
    if not all(options) or len(set(options)) != 5:
        return None
    if any(re.match(r"^[A-E]\)", text) for text in options):
        return None

    # Ví dụ nhãn C là 240 nhưng lời giải kết thúc bằng "70 meters" thì bỏ qua.
    # So khớp văn bản ở cuối, không khẳng định phép tính trong lời giải là đúng.
    reasoning = row.output[:conclusion.start()].rstrip(" \t\r\n.")
    expected = options["ABCDE".index(row.answer)]
    if not reasoning.endswith(expected):
        return None
    prefix = reasoning[:-len(expected)]
    if not prefix.strip() or prefix[-1] not in " \t\n=→>:":
        return None  # tránh khớp "5" trong "35" hoặc "1/5"
    if prefix.rstrip().endswith(("+", "-", "/", "*", "^", "×", "÷")):
        return None  # "1 / 5" cũng không phải kết quả "5"

    kept = choices.rsplit("(E)", 1)[0].rstrip()
    if DEPENDS_ON_CHOICES.search("\n".join([question, kept, row.output])):
        return None
    return question + marker + kept


def question_key(frame):
    """Cùng khóa với cell 43 của EDA, chỉ bỏ khoảng trắng khi so sánh."""
    return frame["question"].map(lambda q: "".join(q.split()))


def make_copies(train, fraction=0.10, seed=42, *, excluded_questions=()):
    """Chọn theo tỷ lệ trên train gốc. Giữ index để đối chiếu từng cặp."""
    if not train["source"].eq(SOURCE).all() or not train.index.is_unique:
        raise ValueError("Cần tập AQuA CoT gốc với index duy nhất.")
    if not 0 < fraction <= 1:
        raise ValueError("Tỷ lệ phải lớn hơn 0 và không vượt 1.")

    n = round(len(train) * fraction)
    candidates = train.copy()
    candidates["instruction"] = [without_e(row) for row in train.itertuples()]
    candidates = candidates.dropna(subset=["instruction"])
    candidates = candidates[~candidates["instruction"].isin(train["instruction"])]

    # Xáo trộn trước khi chọn một bản cho mỗi đề để tránh ưu tiên dòng đầu.
    candidates = candidates.sample(frac=1, random_state=seed)
    candidates = candidates.loc[~question_key(candidates).duplicated()]
    # Loại đề đã xem thủ công sau khi xáo trộn để giữ thứ tự các mẫu khác.
    candidates = candidates.loc[~candidates["question"].isin(excluded_questions)]
    if len(candidates) < n:
        raise ValueError(f"Chỉ có {len(candidates)} đề hợp lệ, cần {n}.")
    return candidates.head(n).copy()

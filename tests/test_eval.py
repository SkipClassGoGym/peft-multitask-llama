"""In một mẫu mỗi task và tự kiểm tra phần chấm trên CPU. Chạy: python -m tests.test_eval"""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from src.chat import data as chat_data
from src.chat import evaluate as chat_eval
from src.mathqa import data as mathqa_data
from src.mathqa import evaluate as mathqa_eval
from src.medqa import data as medqa_data

SPLITS = Path(__file__).parent.parent / "data/splits"
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")


def load(folder):
    return pd.read_parquet(SPLITS / folder / "validation.parquet").head(3)


def test_prompts():
    for task, folder in [(medqa_data, "medmcqa"), (mathqa_data, "mathinstruct")]:
        row = load(folder).to_dict("records")[0]
        print(f"\n===== {folder} =====")
        for m in task.build_prompt(row) + task.build_completion(row):
            print(f"[{m['role']}] {m['content']}")
    print("\n===== chat =====")
    for m in chat_data.build_messages(load("chat").to_dict("records")[0]):
        print(f"[{m['role']}] {m['content']}")


def test_chat_labels():
    row = {"conversations": [{"from": "human", "value": "Chào"}, {"from": "gpt", "value": "Xin chào!"},
                             {"from": "human", "value": "Tạm biệt"}, {"from": "gpt", "value": "Hẹn gặp lại."}]}
    _, labels = chat_data.tokenize_chat(tok, row)
    assert tok.decode([t for t in labels if t != -100]) == "Xin chào!<|eot_id|>Hẹn gặp lại.<|eot_id|>"


def test_chat_loss():
    """Một hội thoại phải cho cùng loss với cách tính label -100 có sẵn của Transformers."""
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2)).eval()
    df = load("chat").head(1)
    ids, labels = chat_data.tokenize_chat(tok, df.to_dict("records")[0])
    with torch.no_grad():
        expected = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss.item()
    assert abs(chat_eval.evaluate(model, tok, df)["loss"] - expected) < 1e-4


def test_parse_answer():
    assert mathqa_eval.parse_answer("The answer is A sai.\nThe answer is (c).") == "C"
    assert mathqa_eval.parse_answer("The answer is A vì 2 + 3 = 5") is None


def test_mcq_resume():
    df = load("mathinstruct")
    gold = df["answer"].tolist()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "math.jsonl"
        # Câu 1 đúng, rồi Colab ngắt ở câu 2.
        with patch.object(mathqa_eval, "predict", side_effect=[(gold[0], "", 1), KeyboardInterrupt]):
            try:
                mathqa_eval.evaluate(None, None, df, path)
            except KeyboardInterrupt:
                pass
        with patch.object(mathqa_eval, "predict", side_effect=[(None, "", 1), (gold[2], "", 1)]):
            result = mathqa_eval.evaluate(None, None, df, path)
        assert result == {"correct": 2, "total": 3, "accuracy": 2 / 3, "unparsed": 1}
        try:
            mathqa_eval.evaluate(None, None, df.iloc[::-1], path)
        except ValueError:
            pass
        else:
            raise AssertionError("Phải từ chối file kết quả của tập khác")


if __name__ == "__main__":
    for test in (test_prompts, test_chat_labels, test_chat_loss, test_parse_answer, test_mcq_resume):
        test()
    print("\nOK")

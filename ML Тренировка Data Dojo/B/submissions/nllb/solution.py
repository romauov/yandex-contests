import json
import pickle

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


MODEL_DIR = "./weights"
MAX_NEW_TOKENS = 256
SRC_LANG = "rus_Cyrl"
TGT_LANG = "abk_Abkh"


def main() -> None:
    with open("input.pickle", "rb") as f:
        rows = pickle.load(f)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    tokenizer.src_lang = SRC_LANG

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to(device)
    model.eval()

    forced_bos_id = tokenizer.convert_tokens_to_ids(TGT_LANG)

    results = []
    for row in rows:
        inputs = tokenizer(row["src"], return_tensors="pt", truncation=True).to(device)
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_id,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        results.append({"rid": row["rid"], "translation": translation})

    with open("output.json", "w") as f:
        json.dump(results, f, ensure_ascii=False)


if __name__ == "__main__":
    main()

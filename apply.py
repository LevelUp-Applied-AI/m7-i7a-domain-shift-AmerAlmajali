"""
Module 7 Week A — Integration Task: Domain-Shift Analysis.

Load a fine-tuned classifier from Hugging Face Hub and apply it to a corpus
of tech / entertainment / digital-culture news articles. The model id is read
from the environment (MODEL_HUB_ID), so the same code runs against your real
model locally and a substitute public model in CI.

The model you trained in Lab 7A is an app-review sentiment classifier
(negative / neutral / positive). The news corpus is prose, not consumer
reviews — the gap between the two is the domain shift you analyze.

Reads label names from model.config.id2label — do NOT hard-code class names.
"""

import os

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv  # python-dotenv; provided in requirements.txt
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_classifier(model_hub_id: str):
    """
    Load model and tokenizer from Hugging Face Hub.

    Returns (model, tokenizer).
    """
    model = AutoModelForSequenceClassification.from_pretrained(model_hub_id)
    tokenizer = AutoTokenizer.from_pretrained(model_hub_id)
    model.eval()
    return model, tokenizer
    # TODO: AutoModelForSequenceClassification.from_pretrained(model_hub_id)
    # TODO: AutoTokenizer.from_pretrained(model_hub_id)
    # TODO: return both
    raise NotImplementedError


def predict(text: str, model, tokenizer):
    """
    Predict label and probability for a single string.

    Read the label name from model.config.id2label — do not hard-code.

    Returns (predicted_label_name, predicted_probability).
    """
    inputs = tokenizer(
        text, truncation=True, padding=True, return_tensors="pt", max_length=128
    )
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    probabilities = torch.softmax(logits, dim=-1)
    predicted_idx = torch.argmax(probabilities, dim=-1).item()
    predict_probability = probabilities[0, predicted_idx].item()
    predicted_label_name = model.config.id2label[predicted_idx]
    return predicted_label_name, float(predict_probability)

    # TODO: tokenize text with truncation, max_length=128, return_tensors="pt"
    # TODO: forward pass under torch.no_grad()
    # TODO: softmax the logits along the last dim
    # TODO: get argmax index and the probability at that index
    # TODO: convert the index to a label name using model.config.id2label\\
    # TODO: return (label_name, float(probability))
    raise NotImplementedError


def apply_to_corpus(csv_path: str, model_hub_id: str, output_path: str) -> None:
    """
    Read corpus CSV (columns: article_id, text, category_keyword, source),
    predict for every row using the `text` column as model input,
    write predictions to output_path.

    Output columns: article_id, text_excerpt, predicted_label, predicted_probability.
    text_excerpt is the first 200 characters of the article text.
    """
    df = pd.read_csv(csv_path)
    model, tokenizer = load_classifier(model_hub_id)
    outputs = []
    for _, row in df.iterrows():

        predicted_label_name, predict_probability = predict(
            row["text"], model, tokenizer
        )
        outputs.append(
            {
                "article_id": row["article_id"],
                "text_excerpt": row["text"][:200],
                "predicted_label": predicted_label_name,
                "predicted_probability": predict_probability,
            }
        )
    output_df = pd.DataFrame(
        outputs,
        columns=[
            "article_id",
            "text_excerpt",
            "predicted_label",
            "predicted_probability",
        ],
    )
    output_df.to_csv(output_path, index=False)

    # TODO: load model and tokenizer once (do not re-load per row)
    # TODO: read the CSV with pandas
    # TODO: iterate over rows, calling predict() on the `text` column
    # TODO: build a DataFrame with the four output columns
    # TODO: write to output_path with index=False


def main() -> None:
    """Read env vars; orchestrate."""
    load_dotenv()  # loads .env if present

    model_hub_id = os.environ.get("MODEL_HUB_ID")
    if not model_hub_id:
        raise SystemExit(
            "MODEL_HUB_ID is not set. Either set it in your environment or copy "
            ".env.example to .env and fill in your Hugging Face Hub model id."
        )

    corpus_path = os.environ.get("CORPUS_PATH", "data/tech_news_articles.csv")
    output_path = os.environ.get("OUTPUT_PATH", "predictions.csv")

    apply_to_corpus(corpus_path, model_hub_id, output_path)
    print(f"Wrote {output_path}")
    


if __name__ == "__main__":
    main()

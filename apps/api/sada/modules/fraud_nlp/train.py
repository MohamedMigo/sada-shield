"""Train and evaluate the baseline on the verified ASLC-448 text release."""

import argparse
from collections import Counter
import json
from pathlib import Path

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from sada.config import fraud_model_path
from . import dataset as source
from .dataset import LABELS, Example, load_aslc448, split_examples
from .model import MODEL_ID, new_pipeline, save_model


def evaluate(pipeline, rows: list[Example]) -> dict:
    vectors = pipeline["tfidf"].transform([row.text for row in rows])
    supported = vectors.getnnz(axis=1) > 0
    truth = [row.label for row, keep in zip(rows, supported) if keep]
    # If every row was out of vocabulary, no classification metric is defined.
    if not truth:
        return {
            "evaluated": 0, "abstained": len(rows),
            "precision": None, "recall": None, "f1": None,
            "confusion_matrix": [[0, 0], [0, 0]],
        }
    predicted = pipeline["lr"].predict(vectors[supported])
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", pos_label="scam", zero_division=0,
    )
    return {
        "evaluated": len(truth), "abstained": len(rows) - len(truth),
        "precision": float(precision), "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=list(LABELS)).tolist(),
    }


def train(dataset: Path, output: Path) -> dict:
    if dataset.resolve() == output.resolve():
        raise ValueError("Choose a model output separate from the dataset.")
    parts, audit = split_examples(load_aslc448(dataset))
    training = parts["train"]
    pipeline = new_pipeline().fit([row.text for row in training], [row.label for row in training])
    report = {
        "model_id": MODEL_ID, "dataset_doi": source.DATASET_DOI, "license": "CC BY 4.0",
        "dataset_sha256": source.WORKBOOK_SHA256, "split": audit,
        "class_counts": {name: dict(Counter(row.label for row in rows)) for name, rows in parts.items()},
        "matrix_order": list(LABELS), "positive_class": "scam",
        "validation": evaluate(pipeline, parts["validation"]), "test": evaluate(pipeline, parts["test"]),
    }
    ids = {name: [row.id for row in rows] for name, rows in parts.items()}
    save_model(output, pipeline, {**report, "split_ids": ids})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="ASLC-448 v5 Excel transcript workbook")
    parser.add_argument("--output", type=Path, default=fraud_model_path())
    args = parser.parse_args()
    try:
        report = train(args.dataset, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Training stopped: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

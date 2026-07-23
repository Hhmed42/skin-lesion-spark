"""Evaluation.

Accuracy is reported last and deliberately. With 67% of the dataset in one
class, a model that always predicts 'nv' scores 0.67 accuracy while being
clinically useless. Macro F1 and per-class recall on the malignant classes are
the numbers that decide whether this model is worth anything.
"""

from __future__ import annotations

import argparse
import logging

from pyspark.ml import PipelineModel
from pyspark.mllib.evaluation import MulticlassMetrics
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src import config
from src.data_prep import get_spark, train_test_split
from src.train import prepare

log = logging.getLogger(__name__)


def _label_lookup(model: PipelineModel) -> list[str]:
    """Recover original class names from the fitted label StringIndexer."""
    return list(model.stages[0].labels)


def overall_metrics(predictions: DataFrame) -> dict[str, float]:
    """Accuracy, weighted F1 and macro F1."""
    rdd = predictions.select("prediction", "label").rdd.map(
        lambda r: (float(r["prediction"]), float(r["label"]))
    )
    m = MulticlassMetrics(rdd)

    labels = sorted({float(x) for x in predictions.select("label").distinct().toPandas()["label"]})
    macro_f1 = sum(m.fMeasure(lbl) for lbl in labels) / len(labels)

    return {
        "accuracy": m.accuracy,
        "weighted_f1": m.weightedFMeasure(),
        "macro_f1": macro_f1,
    }


def per_class_metrics(predictions: DataFrame, labels: list[str]) -> list[dict]:
    """Precision, recall, F1 and support for each class."""
    rdd = predictions.select("prediction", "label").rdd.map(
        lambda r: (float(r["prediction"]), float(r["label"]))
    )
    m = MulticlassMetrics(rdd)

    support = {
        row["label"]: row["count"]
        for row in predictions.groupBy("label").count().collect()
    }

    rows = []
    for idx, name in enumerate(labels):
        rows.append(
            {
                "class": name,
                "description": config.CLASS_NAMES.get(name, ""),
                "high_stakes": name in config.HIGH_STAKES,
                "precision": m.precision(float(idx)),
                "recall": m.recall(float(idx)),
                "f1": m.fMeasure(float(idx)),
                "support": support.get(float(idx), 0),
            }
        )
    return rows


def confusion_matrix(predictions: DataFrame, labels: list[str]):
    """Return the confusion matrix as a nested list, rows = true class."""
    rdd = predictions.select("prediction", "label").rdd.map(
        lambda r: (float(r["prediction"]), float(r["label"]))
    )
    matrix = MulticlassMetrics(rdd).confusionMatrix().toArray()
    return matrix.tolist()


def most_confused_pairs(matrix, labels: list[str], top_n: int = 5):
    """The off-diagonal cells with the highest counts.

    This is where error analysis actually starts — knowing that macro F1 is
    0.58 tells you the model is weak somewhere; this tells you where.
    """
    pairs = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i != j and matrix[i][j] > 0:
                pairs.append(
                    {
                        "true": true_label,
                        "predicted": pred_label,
                        "count": int(matrix[i][j]),
                        "missed_malignancy": (
                            true_label in config.HIGH_STAKES
                            and pred_label not in config.HIGH_STAKES
                        ),
                    }
                )
    return sorted(pairs, key=lambda p: -p["count"])[:top_n]


def report(model: PipelineModel, test_df: DataFrame) -> dict:
    """Score a fitted model on held-out data and log a full report."""
    predictions = model.transform(test_df)
    labels = _label_lookup(model)

    overall = overall_metrics(predictions)
    per_class = per_class_metrics(predictions, labels)
    matrix = confusion_matrix(predictions, labels)
    confused = most_confused_pairs(matrix, labels)

    log.info("\n--- Overall ---")
    log.info("Macro F1     %.3f   <- headline metric under class imbalance", overall["macro_f1"])
    log.info("Weighted F1  %.3f", overall["weighted_f1"])
    log.info("Accuracy     %.3f   (majority-class baseline is ~0.67)", overall["accuracy"])

    log.info("\n--- Per class ---")
    log.info("%-7s %9s %8s %8s %8s", "class", "precision", "recall", "f1", "support")
    for row in sorted(per_class, key=lambda r: -r["support"]):
        marker = " *" if row["high_stakes"] else "  "
        log.info(
            "%-7s %9.3f %8.3f %8.3f %8d%s",
            row["class"], row["precision"], row["recall"],
            row["f1"], row["support"], marker,
        )
    log.info("* clinically high-stakes: a false negative is the costly error")

    log.info("\n--- Most confused pairs ---")
    for p in confused:
        flag = "  <-- MISSED MALIGNANCY" if p["missed_malignancy"] else ""
        log.info("true %-6s predicted as %-6s  n=%d%s",
                 p["true"], p["predicted"], p["count"], flag)

    return {
        "overall": overall,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "labels": labels,
        "most_confused": confused,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Evaluate a saved model.")
    parser.add_argument("--features", default="embeddings.parquet")
    parser.add_argument("--model-dir", default=str(config.MODEL_DIR))
    parser.add_argument("--variant", default="multimodal",
                        choices=["multimodal", "metadata-only"])
    args = parser.parse_args()

    spark = get_spark()
    df = prepare(spark.read.parquet(args.features))
    _, test_df = train_test_split(df)

    model = PipelineModel.load(f"{args.model_dir}/{args.variant}")
    report(model, test_df)
    spark.stop()

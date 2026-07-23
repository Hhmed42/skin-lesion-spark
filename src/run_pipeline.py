"""End-to-end run: extract features, train both variants, compare, write results.

    python -m src.run_pipeline --data-dir data --output-dir results

Embedding extraction is skipped when the cache already exists, so re-runs after
the first are fast.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src import config
from src.data_prep import class_distribution, get_spark, load_metadata, train_test_split
from src.evaluate import report
from src.features import build_feature_table
from src.train import build_pipeline, prepare

log = logging.getLogger(__name__)


def main(data_dir: str, output_dir: str, model_dir: str, force_extract: bool):
    spark = get_spark()
    cache = Path(output_dir) / "embeddings.parquet"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. Features -----------------------------------------------------------
    if cache.exists() and not force_extract:
        log.info("Using cached embeddings at %s", cache)
    else:
        log.info("Extracting embeddings (this is the slow step)...")
        table = build_feature_table(
            spark, f"{data_dir}/HAM10000_metadata.csv", f"{data_dir}/images"
        )
        table.write.mode("overwrite").parquet(str(cache))

    df = prepare(spark.read.parquet(str(cache)))
    class_distribution(df)

    # 2. Split once, share across both variants so the comparison is fair ---
    train_df, test_df = train_test_split(df)
    train_df.cache()
    test_df.cache()

    # 3. Train and evaluate both variants -----------------------------------
    results = {}
    for variant, use_images in [("metadata-only", False), ("multimodal", True)]:
        log.info("\n=== %s ===", variant.upper())
        model = build_pipeline(use_images=use_images).fit(train_df)
        model.write().overwrite().save(f"{model_dir}/{variant}")
        results[variant] = report(model, test_df)

    # 4. The comparison that is the point of the project --------------------
    base = results["metadata-only"]["overall"]
    multi = results["multimodal"]["overall"]

    log.info("\n=== ABLATION: does image data earn its place? ===")
    log.info("%-14s %10s %12s %10s", "", "accuracy", "weighted F1", "macro F1")
    log.info("%-14s %10.3f %12.3f %10.3f", "metadata-only",
             base["accuracy"], base["weighted_f1"], base["macro_f1"])
    log.info("%-14s %10.3f %12.3f %10.3f", "multimodal",
             multi["accuracy"], multi["weighted_f1"], multi["macro_f1"])
    log.info("%-14s %+10.3f %+12.3f %+10.3f", "delta",
             multi["accuracy"] - base["accuracy"],
             multi["weighted_f1"] - base["weighted_f1"],
             multi["macro_f1"] - base["macro_f1"])
    log.info(
        "\nIf the macro F1 delta exceeds the accuracy delta, the image "
        "embeddings are helping most on the rare classes — which is the "
        "outcome that matters clinically."
    )

    out = Path(output_dir) / "metrics.json"
    out.write_text(json.dumps(results, indent=2, default=float))
    log.info("Wrote %s", out)

    spark.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Run the full pipeline.")
    parser.add_argument("--data-dir", default=str(config.DATA_DIR))
    parser.add_argument("--output-dir", default=str(config.OUTPUT_DIR))
    parser.add_argument("--model-dir", default=str(config.MODEL_DIR))
    parser.add_argument("--force-extract", action="store_true",
                        help="Re-extract embeddings even if a cache exists.")
    args = parser.parse_args()

    main(args.data_dir, args.output_dir, args.model_dir, args.force_extract)

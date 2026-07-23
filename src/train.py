"""Model training.

Two pipelines are defined on purpose:

  build_pipeline(use_images=False)  metadata-only baseline
  build_pipeline(use_images=True)   multimodal

Running both is the experiment. A single multimodal number proves nothing on
its own — the ablation is what shows the image embeddings are carrying signal
rather than decoration.
"""

from __future__ import annotations

import argparse
import logging

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import array_to_vector
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src import config
from src.data_prep import add_class_weights, get_spark, train_test_split

log = logging.getLogger(__name__)


def build_pipeline(use_images: bool = True) -> Pipeline:
    """Assemble the feature-engineering and classification stages."""
    stages = []

    # Label: dx -> numeric index, ordered by frequency so index 0 is 'nv'.
    stages.append(
        StringIndexer(inputCol="dx", outputCol="label", handleInvalid="keep")
    )

    # Categorical metadata -> index -> one-hot.
    for col in config.METADATA_CATEGORICAL:
        stages.append(
            StringIndexer(inputCol=col, outputCol=f"{col}_idx", handleInvalid="keep")
        )
        stages.append(
            OneHotEncoder(inputCol=f"{col}_idx", outputCol=f"{col}_ohe")
        )

    feature_cols = config.METADATA_NUMERIC + [
        f"{c}_ohe" for c in config.METADATA_CATEGORICAL
    ]
    if use_images:
        feature_cols.append("embedding_vec")

    stages.append(
        VectorAssembler(
            inputCols=feature_cols, outputCol="features", handleInvalid="skip"
        )
    )

    stages.append(
        LogisticRegression(
            featuresCol="features",
            labelCol="label",
            weightCol="classWeight",
            family="multinomial",
            maxIter=config.LR_MAX_ITER,
            regParam=config.LR_REG_PARAM,
            elasticNetParam=config.LR_ELASTIC_NET,
        )
    )

    return Pipeline(stages=stages)


def prepare(df: DataFrame) -> DataFrame:
    """Convert the stored embedding array into an MLlib vector and weight rows."""
    if "embedding" in df.columns:
        df = df.withColumn("embedding_vec", array_to_vector(F.col("embedding")))
    return add_class_weights(df)


def train(
    features_path: str,
    model_dir: str,
    use_images: bool = True,
) -> tuple[PipelineModel, DataFrame]:
    """Fit a pipeline and return (model, held-out test set)."""
    spark = get_spark()
    df = prepare(spark.read.parquet(features_path))

    train_df, test_df = train_test_split(df)
    train_df.cache()

    variant = "multimodal" if use_images else "metadata-only"
    log.info("Training %s pipeline on %d rows", variant, train_df.count())

    model = build_pipeline(use_images=use_images).fit(train_df)

    out = f"{model_dir}/{variant}"
    model.write().overwrite().save(out)
    log.info("Saved %s model to %s", variant, out)

    return model, test_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Train the classifier.")
    parser.add_argument("--features", default="embeddings.parquet")
    parser.add_argument("--model-dir", default=str(config.MODEL_DIR))
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Train the ablation baseline without image embeddings.",
    )
    args = parser.parse_args()

    train(args.features, args.model_dir, use_images=not args.metadata_only)

"""Metadata loading, class weighting, and train/test splitting.

The important function here is `train_test_split`. HAM10000 stores multiple
images of the same physical lesion under one `lesion_id`. Splitting rows at
random puts near-duplicate images on both sides of the boundary, so the test
set is partly memorised rather than predicted. Grouping the split by lesion_id
fixes that at the cost of a lower — and truthful — score.
"""

from __future__ import annotations

import argparse
import logging

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src import config

log = logging.getLogger(__name__)


def get_spark(app_name: str = config.SPARK_APP_NAME) -> SparkSession:
    """Build a SparkSession sized for local embedding work."""
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.driver.memory", config.SPARK_DRIVER_MEMORY)
        .config("spark.driver.maxResultSize", config.SPARK_MAX_RESULT_SIZE)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )


def load_metadata(spark: SparkSession, metadata_csv: str) -> DataFrame:
    """Load HAM10000_metadata.csv and impute missing ages with the median.

    Columns: lesion_id, image_id, dx, dx_type, age, sex, localization
    """
    df = spark.read.csv(metadata_csv, header=True, inferSchema=True)

    median_age = df.approxQuantile("age", [0.5], 0.01)[0]
    log.info("Imputing missing age with median: %.1f", median_age)

    df = df.withColumn(
        "age", F.when(F.col("age").isNull(), F.lit(median_age)).otherwise(F.col("age"))
    )

    # 'unknown' appears in sex and localization; keep it as its own level rather
    # than dropping the row — missingness may itself be informative.
    for col in config.METADATA_CATEGORICAL:
        df = df.withColumn(
            col, F.when(F.col(col).isNull(), F.lit("unknown")).otherwise(F.col(col))
        )

    return df


def add_class_weights(df: DataFrame, label_col: str = "dx") -> DataFrame:
    """Attach an inverse-frequency weight to every row.

    weight = n_total / (n_classes * n_class)

    This makes the total weight contributed by each class equal, so the rare
    malignant classes are not drowned out by nevi during training. Chosen over
    oversampling because it introduces no duplicated or synthetic images.
    """
    counts = df.groupBy(label_col).count().collect()
    total = sum(row["count"] for row in counts)
    n_classes = len(counts)

    weights = {
        row[label_col]: total / (n_classes * row["count"]) for row in counts
    }
    for cls, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        log.info("class weight  %-6s %.3f", cls, w)

    mapping = F.create_map([F.lit(x) for kv in weights.items() for x in kv])
    return df.withColumn("classWeight", mapping[F.col(label_col)])


def train_test_split(
    df: DataFrame,
    test_fraction: float = config.TEST_FRACTION,
    seed: int = config.RANDOM_SEED,
    group_by_lesion: bool = config.GROUP_SPLIT_BY_LESION,
) -> tuple[DataFrame, DataFrame]:
    """Split into train/test, optionally grouping by lesion_id.

    With group_by_lesion=True, every image of a given lesion lands entirely on
    one side of the split. This is the correct evaluation protocol for this
    dataset and will produce lower scores than a random split.
    """
    if not group_by_lesion:
        log.warning(
            "Random split requested — sibling images of the same lesion will "
            "appear in both train and test. Metrics will be optimistic."
        )
        return df.randomSplit([1 - test_fraction, test_fraction], seed=seed)

    lesions = df.select("lesion_id").distinct()
    train_lesions, test_lesions = lesions.randomSplit(
        [1 - test_fraction, test_fraction], seed=seed
    )

    train = df.join(F.broadcast(train_lesions), on="lesion_id", how="inner")
    test = df.join(F.broadcast(test_lesions), on="lesion_id", how="inner")

    log.info(
        "Lesion-grouped split: %d train images / %d test images across "
        "%d / %d distinct lesions",
        train.count(), test.count(), train_lesions.count(), test_lesions.count(),
    )
    return train, test


def class_distribution(df: DataFrame, label_col: str = "dx") -> None:
    """Log the class distribution — worth eyeballing before every run."""
    total = df.count()
    rows = df.groupBy(label_col).count().orderBy(F.desc("count")).collect()
    for row in rows:
        log.info(
            "%-6s %-46s %5d  (%.1f%%)",
            row[label_col],
            config.CLASS_NAMES.get(row[label_col], ""),
            row["count"],
            100 * row["count"] / total,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Inspect the HAM10000 metadata.")
    parser.add_argument("--metadata", default=str(config.METADATA_CSV))
    args = parser.parse_args()

    spark = get_spark()
    meta = load_metadata(spark, args.metadata)
    class_distribution(meta)
    train, test = train_test_split(add_class_weights(meta))
    spark.stop()

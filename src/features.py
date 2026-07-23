"""Image embedding extraction.

Spark MLlib has no convolutional layers, so images have to become vectors
before they can be modelled. Each JPEG is encoded once through a frozen
InceptionV3 (ImageNet weights, global average pooling) into a 2048-dim vector,
and the result is cached to Parquet. Extraction is the expensive step; caching
means it runs once and every subsequent training iteration is cheap.

The encoder is broadcast per-executor rather than per-row — loading InceptionV3
inside the UDF body would reload the weights for every batch.
"""

from __future__ import annotations

import argparse
import io
import logging

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, FloatType

from src import config
from src.data_prep import get_spark, load_metadata

log = logging.getLogger(__name__)

# Module-level cache: one model instance per executor process.
_MODEL = None


def _get_encoder():
    """Load InceptionV3 once per executor process."""
    global _MODEL
    if _MODEL is None:
        from tensorflow.keras.applications import InceptionV3

        _MODEL = InceptionV3(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(*config.IMAGE_SIZE, 3),
        )
        log.info("InceptionV3 encoder loaded on executor")
    return _MODEL


@F.pandas_udf(ArrayType(FloatType()))
def embed_images(content: pd.Series) -> pd.Series:
    """Encode a batch of raw JPEG bytes into 2048-dim embeddings."""
    from PIL import Image
    from tensorflow.keras.applications.inception_v3 import preprocess_input

    model = _get_encoder()
    batch = []

    for raw in content:
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize(config.IMAGE_SIZE)
        batch.append(np.asarray(img, dtype=np.float32))

    arr = preprocess_input(np.stack(batch))
    embeddings = model.predict(arr, batch_size=len(batch), verbose=0)
    return pd.Series(list(embeddings.astype(np.float32)))


def extract_embeddings(spark: SparkSession, image_dir: str) -> DataFrame:
    """Read every JPEG under image_dir and return (image_id, embedding)."""
    images = (
        spark.read.format("binaryFile")
        .option("pathGlobFilter", "*.jpg")
        .option("recursiveFileLookup", "true")
        .load(image_dir)
        .repartition(64)  # keep executor memory bounded during encoding
    )

    # Derive image_id from the filename: /path/ISIC_0024306.jpg -> ISIC_0024306
    images = images.withColumn(
        "image_id", F.regexp_extract(F.col("path"), r"([^/]+)\.jpg$", 1)
    )

    log.info("Encoding %d images...", images.count())
    return images.select("image_id", embed_images("content").alias("embedding"))


def build_feature_table(
    spark: SparkSession, metadata_csv: str, image_dir: str
) -> DataFrame:
    """Join metadata with image embeddings into one modelling table."""
    meta = load_metadata(spark, metadata_csv)
    embeddings = extract_embeddings(spark, image_dir)

    joined = meta.join(embeddings, on="image_id", how="inner")

    n_meta, n_joined = meta.count(), joined.count()
    if n_joined < n_meta:
        log.warning(
            "%d metadata rows had no matching image file and were dropped",
            n_meta - n_joined,
        )
    return joined


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Extract and cache embeddings.")
    parser.add_argument("--data-dir", default=str(config.DATA_DIR))
    parser.add_argument("--output", default="embeddings.parquet")
    args = parser.parse_args()

    spark = get_spark()
    table = build_feature_table(
        spark,
        f"{args.data_dir}/HAM10000_metadata.csv",
        f"{args.data_dir}/images",
    )
    table.write.mode("overwrite").parquet(args.output)
    log.info("Wrote feature table to %s", args.output)
    spark.stop()

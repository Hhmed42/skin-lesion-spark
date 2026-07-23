"""Central configuration for the skin lesion classification pipeline."""

from pathlib import Path

# --- Paths -----------------------------------------------------------------

DATA_DIR = Path("data")
METADATA_CSV = DATA_DIR / "HAM10000_metadata.csv"
IMAGE_DIR = DATA_DIR / "images"
OUTPUT_DIR = Path("results")
MODEL_DIR = Path("models")

# --- Classes ---------------------------------------------------------------

CLASSES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]

CLASS_NAMES = {
    "nv": "Melanocytic nevus",
    "mel": "Melanoma",
    "bkl": "Benign keratosis",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "vasc": "Vascular lesion",
    "df": "Dermatofibroma",
}

# Classes where a false negative carries clinical cost. Reported separately.
HIGH_STAKES = ["mel", "bcc", "akiec"]

# --- Feature extraction ----------------------------------------------------

IMAGE_SIZE = (299, 299)   # InceptionV3 native input
EMBEDDING_DIM = 2048      # after global average pooling
EMBEDDING_BATCH_SIZE = 64

METADATA_NUMERIC = ["age"]
METADATA_CATEGORICAL = ["sex", "localization", "dx_type"]

# --- Split -----------------------------------------------------------------

TEST_FRACTION = 0.2
RANDOM_SEED = 42

# Group the split by lesion_id. HAM10000 contains multiple images of the same
# physical lesion; a random split leaks sibling images across the boundary and
# inflates every metric. Set to False only to reproduce the original run.
GROUP_SPLIT_BY_LESION = True

# --- Model -----------------------------------------------------------------

LR_MAX_ITER = 100
LR_REG_PARAM = 0.01
LR_ELASTIC_NET = 0.0      # pure L2

# --- Spark -----------------------------------------------------------------

SPARK_APP_NAME = "skin-lesion-multimodal"
SPARK_DRIVER_MEMORY = "8g"
SPARK_MAX_RESULT_SIZE = "4g"

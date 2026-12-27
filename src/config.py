
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Group-based dataset
DATA_DIR = PROJECT_ROOT / "dataset" / "chest_xray_group_split"

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0

NUM_CLASSES = 2

CLASS_NAMES = [
    "NORMAL",
    "PNEUMONIA"
]

SEED = 42

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

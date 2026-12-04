import os
from pathlib import Path

from dotenv import load_dotenv

SOURCE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = SOURCE_ROOT if (SOURCE_ROOT / "data").exists() else Path.cwd()
ROOT = Path(os.getenv("NLP_LAB_ROOT", DEFAULT_ROOT)).resolve()
load_dotenv(ROOT / ".env")
DATA_PATH = ROOT / "data" / "intents.csv"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "intent_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
ERRORS_PATH = ARTIFACT_DIR / "error_analysis.csv"
KNOWLEDGE_PATH = ROOT / "data" / "knowledge_base.json"
RANDOM_STATE = 42

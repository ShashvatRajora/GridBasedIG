import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

print("HF_HOME:", os.getenv("HF_HOME"))
print("MODEL_NAME:", os.getenv("MODEL_NAME"))
print("MODEL_DIR:", os.getenv("MODEL_DIR"))
print("STORAGE_DIR:", os.getenv("STORAGE_DIR"))
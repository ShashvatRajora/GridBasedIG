from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

import os

HF_HOME = os.getenv("HF_HOME")

if not HF_HOME:
    raise RuntimeError("HF_HOME is missing")

os.environ["HF_HOME"] = HF_HOME
os.environ["HF_HUB_CACHE"] = os.path.join(HF_HOME, "hub")

from huggingface_hub import constants

print("Project HF_HOME:")
print(os.environ["HF_HOME"])

print("\nProject HF_HUB_CACHE:")
print(os.environ["HF_HUB_CACHE"])

print("\nHugging Face resolved paths:")
print("HF_HOME:", constants.HF_HOME)
print("HF_HUB_CACHE:", constants.HF_HUB_CACHE)
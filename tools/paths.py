"""Единая точка путей проекта qwen-coder.

Импортируй этот модуль ПЕРВЫМ (до transformers/huggingface_hub),
чтобы HF_HOME указывал на models/hf и модель не качалась в ~/.cache.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin", "engine")
MODELS = os.path.join(ROOT, "models")
TESTS = os.path.join(ROOT, "tests")
HFCACHE = os.path.join(MODELS, "hf")

# все модели HuggingFace живут внутри проекта
os.environ.setdefault("HF_HOME", HFCACHE)

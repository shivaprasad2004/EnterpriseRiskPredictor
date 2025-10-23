# tests/test_models.py
from src.models import build_lr, build_svm, build_ann
import numpy as np

def test_models_creation():
    lr = build_lr()
    svm = build_svm()
    ann = build_ann(10)

    assert lr is not None
    assert svm is not None
    assert ann is not None
    print("✅ All models built successfully!")

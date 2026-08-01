import pytest
from model import load_data, run_pipeline

def test_load_data():
    """Verify that dataset loaded is not empty."""
    X, y = load_data()
    assert X is not None
    assert y is not None
    assert len(X) == 150
    assert len(y) == 150

def test_model_accuracy():
    """Verify that model trains and gets an accuracy higher than 0.3."""
    _, accuracy = run_pipeline()
    print(f"Accuracy in test: {accuracy}")
    assert accuracy > 0.3, f"Expected accuracy > 0.3, but got {accuracy}"

from train import train_model

def test_model():
    assert train_model() >= 0.8
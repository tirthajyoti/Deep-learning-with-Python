import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import notebook_support as support

def test_offline_images(monkeypatch):
    monkeypatch.setattr(support, "CI", True)
    from tensorflow.keras.datasets import mnist, cifar10
    (x,y),(xt,yt)=support.load_dataset(mnist)
    assert x.shape==(128,28,28) and xt.shape==(64,28,28)
    assert set(y)==set(range(10))
    assert np.array_equal(x,support.load_dataset(mnist)[0][0])
    (x,y),_=support.load_dataset(cifar10)
    assert x.shape==(128,32,32,3) and y.shape==(128,1)
    assert support.ci_epochs(50)==1

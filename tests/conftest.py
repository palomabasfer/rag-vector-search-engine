import numpy as np
import pytest

from rag_vector_engine.data import gaussian_mixture


@pytest.fixture(scope="session")
def vectors():
    return gaussian_mixture(1200, dim=32, clusters=12, spread=0.8, seed=1)


@pytest.fixture(scope="session")
def queries():
    return gaussian_mixture(60, dim=32, clusters=12, spread=0.8, seed=2)


@pytest.fixture
def rng():
    return np.random.default_rng(0)

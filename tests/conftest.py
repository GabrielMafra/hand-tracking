"""Shared pytest fixtures."""

import numpy as np
import pytest


@pytest.fixture
def blank_landmarks() -> np.ndarray:
    """21 landmarks all at (0.5, 0.5, 0.0) — hand in frame center."""
    return np.full((21, 3), [0.5, 0.5, 0.0], dtype=np.float32)


@pytest.fixture
def left_edge_landmarks() -> np.ndarray:
    """21 landmarks at x=0.05 — near left edge, outside Active Zone."""
    lms = np.zeros((21, 3), dtype=np.float32)
    lms[:, 0] = 0.05
    lms[:, 1] = 0.5
    return lms


@pytest.fixture
def right_edge_landmarks() -> np.ndarray:
    """21 landmarks at x=0.95 — near right edge, outside Active Zone."""
    lms = np.zeros((21, 3), dtype=np.float32)
    lms[:, 0] = 0.95
    lms[:, 1] = 0.5
    return lms

import numpy as np
import pytest

from bwave.models import Roi


@pytest.fixture
def vessel_frame() -> np.ndarray:
    """Synthetic BGR frame with a horizontal vessel: dark lumen between bright walls."""
    rng = np.random.default_rng(0)
    gray = np.full((200, 240), 110, dtype=float)
    gray[60:68] = 230
    gray[68:132] = 15
    gray[132:140] = 230
    gray += rng.normal(0, 4, gray.shape)
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


@pytest.fixture
def vessel_roi() -> Roi:
    return Roi(x=40, y=30, width=160, height=140)

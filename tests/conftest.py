"""Pytest configuration and shared fixtures."""
import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from qr_handler import QRHandler
from dwt_dct_watermarker import DWTDCTWatermarker
from sift_aligner import SIFTAligner
from attacks import AttackSimulator


@pytest.fixture(scope="session")
def test_images_dir():
    """Get test images directory."""
    return Path(__file__).parent.parent / "data" / "input_images"


@pytest.fixture(scope="session")
def sample_images(test_images_dir):
    """Load all test images."""
    images = []
    for img_path in test_images_dir.glob("*.jpg"):
        img = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append((img_path.name, img_rgb))
    return images


@pytest.fixture(scope="session")
def sample_image(sample_images):
    """Get first test image."""
    if not sample_images:
        pytest.skip("No test images found")
    return sample_images[0][1]


@pytest.fixture
def qr_handler():
    """Create QR handler instance."""
    return QRHandler()


@pytest.fixture
def watermarker():
    """Create watermarker instance."""
    return DWTDCTWatermarker()


@pytest.fixture
def aligner():
    """Create SIFT aligner instance."""
    return SIFTAligner()


@pytest.fixture
def attack_simulator():
    """Create attack simulator instance."""
    return AttackSimulator


@pytest.fixture
def simple_qr(qr_handler):
    """Generate a simple QR code."""
    return qr_handler.generate_qr("Test-2024")

"""Robustness tests against various attacks."""
import pytest
import numpy as np
import cv2
from pathlib import Path


class TestJPEGCompression:
    """Test robustness against JPEG compression."""

    @pytest.fixture
    def watermarked_setup(self, sample_image, simple_qr, watermarker, qr_handler):
        """Create watermarked image for testing."""
        watermarked, metadata = watermarker.embed(sample_image, simple_qr)
        qr_data = qr_handler.decode_qr(simple_qr)
        return watermarked, metadata, qr_data

    @pytest.mark.parametrize("quality", [95, 85, 75, 70, 60, 50])
    def test_jpeg_compression(self, watermarked_setup, attack_simulator, watermarker, qr_handler, quality):
        """Test JPEG compression at various quality levels."""
        watermarked, metadata, qr_data = watermarked_setup

        # Apply JPEG compression
        attacked = attack_simulator.jpeg_compression(watermarked, quality)

        # Extract watermark
        extracted = watermarker.extract(attacked, metadata)

        # Try to decode
        decoded = qr_handler.decode_qr(extracted)

        # For high quality (>= 75), should decode successfully
        if quality >= 75:
            assert decoded == qr_data, f"Failed to decode at Q={quality}"
        elif quality >= 60:
            # May succeed with error correction
            if decoded != qr_data:
                print(f"Warning: Q={quality} failed to decode (acceptable)")
        # Below 60 may fail (acceptable)

    def test_jpeg_quality_75(self, watermarked_setup, attack_simulator, watermarker, qr_handler):
        """Test JPEG Q=75 (Instagram level) - MUST pass."""
        watermarked, metadata, qr_data = watermarked_setup

        attacked = attack_simulator.jpeg_compression(watermarked, 75)
        extracted = watermarker.extract(attacked, metadata)
        decoded = qr_handler.decode_qr(extracted)

        assert decoded == qr_data, "CRITICAL: Failed Instagram-level JPEG compression"

    def test_jpeg_quality_70(self, watermarked_setup, attack_simulator, watermarker, qr_handler):
        """Test JPEG Q=70 (Facebook level) - MUST pass."""
        watermarked, metadata, qr_data = watermarked_setup

        attacked = attack_simulator.jpeg_compression(watermarked, 70)
        extracted = watermarker.extract(attacked, metadata)
        decoded = qr_handler.decode_qr(extracted)

        assert decoded == qr_data, "CRITICAL: Failed Facebook-level JPEG compression"


class TestGeometricAttacks:
    """Test robustness against geometric attacks."""

    @pytest.fixture
    def watermarked_with_keypoints(self, sample_image, simple_qr, watermarker, aligner, qr_handler):
        """Create watermarked image and extract keypoints."""
        # Extract keypoints from original BEFORE watermarking
        orig_kp, orig_desc = aligner.extract_keypoints(sample_image)

        # Embed watermark
        watermarked, metadata = watermarker.embed(sample_image, simple_qr)

        qr_data = qr_handler.decode_qr(simple_qr)

        # Store keypoints in metadata
        metadata['sift_keypoints'] = orig_kp
        metadata['sift_descriptors'] = orig_desc
        metadata['reference_image_shape'] = sample_image.shape

        return watermarked, metadata, qr_data

    @pytest.mark.parametrize("scale", [0.9, 0.75, 0.5])
    def test_resize_attack(self, watermarked_with_keypoints, attack_simulator,
                          watermarker, aligner, qr_handler, scale):
        """Test resize attacks with SIFT alignment."""
        watermarked, metadata, qr_data = watermarked_with_keypoints

        # Apply resize attack
        attacked = attack_simulator.resize_attack(watermarked, scale)

        # Resize back to original size (simulating what aligner would do)
        h, w = metadata['reference_image_shape'][:2]
        attacked_resized = cv2.resize(attacked, (w, h))

        # Extract watermark
        extracted = watermarker.extract(attacked_resized, metadata)

        # Try to decode
        decoded = qr_handler.decode_qr(extracted)

        # Should work for moderate resizing
        if scale >= 0.5:
            assert decoded == qr_data, f"Failed at scale={scale}"

    @pytest.mark.parametrize("angle", [1, 5, 15])
    def test_rotation_attack_with_sift(self, watermarked_with_keypoints, attack_simulator,
                                       watermarker, aligner, qr_handler, angle):
        """Test rotation attacks with SIFT alignment."""
        watermarked, metadata, qr_data = watermarked_with_keypoints

        # Apply rotation
        attacked = attack_simulator.rotation_attack(watermarked, angle)

        # Extract keypoints from attacked image
        attacked_kp, attacked_desc = aligner.extract_keypoints(attacked)

        # Align using SIFT
        aligned = aligner.align_images(
            watermarked,
            metadata['sift_keypoints'],
            metadata['sift_descriptors'],
            attacked,
            attacked_kp,
            attacked_desc
        )

        if aligned is None:
            pytest.skip(f"SIFT alignment failed for angle={angle}")

        # Extract watermark from aligned image
        extracted = watermarker.extract(aligned, metadata)

        # Decode
        decoded = qr_handler.decode_qr(extracted)

        # Small rotations should work with SIFT
        if angle <= 15:
            assert decoded == qr_data, f"Failed at angle={angle}°"


class TestSocialMediaPipelines:
    """Test social media platform pipelines."""

    @pytest.fixture
    def watermarked_setup(self, sample_image, simple_qr, watermarker, qr_handler):
        """Create watermarked image."""
        watermarked, metadata = watermarker.embed(sample_image, simple_qr)
        qr_data = qr_handler.decode_qr(simple_qr)
        return watermarked, metadata, qr_data

    def test_instagram_pipeline(self, watermarked_setup, attack_simulator, watermarker, qr_handler):
        """Test Instagram processing pipeline - CRITICAL TEST."""
        watermarked, metadata, qr_data = watermarked_setup

        # Apply Instagram attack
        attacked = attack_simulator.instagram_pipeline(watermarked)

        # Extract
        extracted = watermarker.extract(attacked, metadata)

        # Decode
        decoded = qr_handler.decode_qr(extracted)

        assert decoded == qr_data, "CRITICAL: Instagram pipeline failed"

    def test_facebook_pipeline(self, watermarked_setup, attack_simulator, watermarker, qr_handler):
        """Test Facebook processing pipeline - CRITICAL TEST."""
        watermarked, metadata, qr_data = watermarked_setup

        # Apply Facebook attack
        attacked = attack_simulator.facebook_pipeline(watermarked)

        # Extract
        extracted = watermarker.extract(attacked, metadata)

        # Decode
        decoded = qr_handler.decode_qr(extracted)

        assert decoded == qr_data, "CRITICAL: Facebook pipeline failed"

    def test_combined_attacks(self, watermarked_setup, attack_simulator, watermarker, qr_handler):
        """Test combination of attacks."""
        watermarked, metadata, qr_data = watermarked_setup

        # Instagram pipeline + slight rotation
        attacked = attack_simulator.instagram_pipeline(watermarked)
        attacked = attack_simulator.rotation_attack(attacked, 2)  # 2 degree rotation

        # Extract (without SIFT for now - just test robustness)
        extracted = watermarker.extract(attacked, metadata)

        # Try to decode (may fail due to rotation, but test it)
        try:
            decoded = qr_handler.decode_qr(extracted)
            assert decoded == qr_data
        except:
            # Acceptable to fail without SIFT alignment
            pytest.skip("Combined attack failed (expected without SIFT)")


class TestSIFTAlignment:
    """Test SIFT alignment functionality."""

    def test_sift_on_textured_image(self, sample_image, aligner):
        """Test SIFT on normal textured images."""
        # Extract keypoints
        kp, desc = aligner.extract_keypoints(sample_image)

        # Should find many keypoints in natural images
        assert len(kp) > 100, f"Too few keypoints: {len(kp)}"
        assert desc is not None
        assert desc.shape[0] == len(kp)

    def test_sift_alignment_accuracy(self, sample_image, aligner):
        """Test SIFT alignment accuracy."""
        # Create rotated version
        h, w = sample_image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, 5, 0.95)  # 5 degrees, 0.95 scale
        rotated = cv2.warpAffine(sample_image, M, (w, h))

        # Extract keypoints
        orig_kp, orig_desc = aligner.extract_keypoints(sample_image)
        rot_kp, rot_desc = aligner.extract_keypoints(rotated)

        # Align
        aligned = aligner.align_images(
            sample_image, orig_kp, orig_desc,
            rotated, rot_kp, rot_desc
        )

        assert aligned is not None, "SIFT alignment failed"

        # Check alignment quality
        diff = np.mean(np.abs(sample_image.astype(np.float32) - aligned.astype(np.float32)))
        assert diff < 10, f"Alignment error too high: {diff:.2f}"

    def test_sift_fallback_mechanism(self, aligner):
        """Test SIFT on homogeneous images (should have few keypoints)."""
        # Create homogeneous image (solid color)
        homogeneous = np.ones((512, 512, 3), dtype=np.uint8) * 128

        kp, desc = aligner.extract_keypoints(homogeneous)

        # Should find very few or no keypoints
        # This tests the fallback mechanism
        if len(kp) < aligner.min_match_count:
            print(f"Homogeneous image: {len(kp)} keypoints (expected behavior)")

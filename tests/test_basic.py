"""Basic functionality tests."""
import pytest
import numpy as np
import cv2
from pathlib import Path


class TestQRHandler:
    """Test QR code generation and decoding."""

    def test_qr_generation(self, qr_handler):
        """Test QR code generation."""
        data = "Owner: Peter | Date: 2024-11-01"
        qr_code = qr_handler.generate_qr(data)

        assert qr_code is not None
        assert qr_code.ndim == 2
        assert qr_code.shape[0] > 0
        assert qr_code.shape[1] > 0

    def test_qr_decode(self, qr_handler):
        """Test QR code decoding."""
        data = "Test-Data-2024"
        qr_code = qr_handler.generate_qr(data)
        decoded = qr_handler.decode_qr(qr_code)

        assert decoded == data

    def test_qr_roundtrip(self, qr_handler):
        """Test QR generation and decoding roundtrip."""
        test_data = [
            "Simple",
            "Owner: Peter",
            "Date: 2024-11-01",
            "Test with spaces and numbers 12345",
        ]

        for data in test_data:
            qr = qr_handler.generate_qr(data)
            decoded = qr_handler.decode_qr(qr)
            assert decoded == data, f"Failed for: {data}"


class TestBasicEmbedding:
    """Test basic watermark embedding and extraction."""

    def test_embed_extract_no_attack(self, sample_image, simple_qr, watermarker, qr_handler):
        """Test embedding and extraction without attacks."""
        # Embed
        watermarked, metadata = watermarker.embed(sample_image, simple_qr)

        # Check output
        assert watermarked.shape == sample_image.shape
        assert 'quality_metrics' in metadata
        assert 'qr_shape' in metadata

        # Extract
        extracted_qr = watermarker.extract(watermarked, metadata)

        assert extracted_qr.shape == simple_qr.shape

        # Decode
        decoded = qr_handler.decode_qr(extracted_qr)
        expected = qr_handler.decode_qr(simple_qr)

        assert decoded == expected

    def test_imperceptibility(self, sample_image, simple_qr, watermarker):
        """Test watermark imperceptibility."""
        watermarked, metadata = watermarker.embed(sample_image, simple_qr)

        psnr = metadata['quality_metrics']['psnr']
        ssim = metadata['quality_metrics']['ssim']

        # Assert quality targets
        assert psnr > 40, f"PSNR too low: {psnr:.2f} dB"
        assert ssim > 0.95, f"SSIM too low: {ssim:.4f}"

    def test_multiple_images(self, sample_images, qr_handler, watermarker):
        """Test embedding on multiple images."""
        if len(sample_images) == 0:
            pytest.skip("No test images available")

        qr_data = "Test-Multi"
        qr_code = qr_handler.generate_qr(qr_data)

        for img_name, img in sample_images[:3]:  # Test first 3 images
            watermarked, metadata = watermarker.embed(img, qr_code)

            # Check quality
            assert metadata['quality_metrics']['psnr'] > 40
            assert metadata['quality_metrics']['ssim'] > 0.95

            # Extract and decode
            extracted = watermarker.extract(watermarked, metadata)
            decoded = qr_handler.decode_qr(extracted)

            assert decoded == qr_data, f"Failed for image: {img_name}"

    def test_capacity_limits(self, sample_image, watermarker, qr_handler):
        """Test capacity limits."""
        # Try with very small QR (should work)
        small_qr = qr_handler.generate_qr("X")
        watermarked, metadata = watermarker.embed(sample_image, small_qr)
        # Just check it works, utilization can vary
        assert 0 < metadata['capacity']['utilization'] <= 1.0

        # Try with larger QR
        large_data = "A" * 50
        large_qr = qr_handler.generate_qr(large_data)

        # This might exceed capacity - handle gracefully
        try:
            watermarked, metadata = watermarker.embed(sample_image, large_qr)
            # If it succeeds, check utilization is high
            assert metadata['capacity']['utilization'] > 0.5
        except ValueError as e:
            # Expected if QR is too large
            assert "too large" in str(e).lower()

    def test_bit_error_rate(self, sample_image, simple_qr, watermarker):
        """Test bit error rate is acceptable."""
        watermarked, metadata = watermarker.embed(sample_image, simple_qr)
        extracted = watermarker.extract(watermarked, metadata)

        # Calculate BER
        orig_bits = (simple_qr > 127).astype(np.uint8)
        extr_bits = (extracted > 127).astype(np.uint8)
        ber = np.mean(orig_bits != extr_bits)

        # BER should be very low for no attack
        assert ber < 0.01, f"BER too high: {ber:.4f}"


class TestMetadata:
    """Test metadata handling."""

    def test_metadata_structure(self, sample_image, simple_qr, watermarker):
        """Test metadata contains required fields."""
        watermarked, metadata = watermarker.embed(sample_image, simple_qr)

        required_fields = [
            'qr_shape',
            'original_shape',
            'watermark_bits',
            'embedding_timestamp',
            'parameters',
            'quality_metrics',
            'capacity'
        ]

        for field in required_fields:
            assert field in metadata, f"Missing field: {field}"

    def test_metadata_values(self, sample_image, simple_qr, watermarker):
        """Test metadata values are correct."""
        watermarked, metadata = watermarker.embed(sample_image, simple_qr)

        # Check shapes (metadata stores as tuple)
        assert tuple(metadata['qr_shape']) == simple_qr.shape
        assert tuple(metadata['original_shape']) == sample_image.shape

        # Check parameters
        assert 'alpha' in metadata['parameters']
        assert 'wavelet' in metadata['parameters']

        # Check metrics
        assert metadata['quality_metrics']['psnr'] > 0
        assert 0 <= metadata['quality_metrics']['ssim'] <= 1

    def test_extraction_without_metadata(self, sample_image, simple_qr, watermarker):
        """Test that extraction requires metadata."""
        watermarked, metadata = watermarker.embed(sample_image, simple_qr)

        # Try extraction with missing metadata fields
        incomplete_metadata = {'qr_shape': metadata['qr_shape']}

        # Should fail or handle gracefully
        try:
            extracted = watermarker.extract(watermarked, incomplete_metadata)
            # If it doesn't fail, at least check it's attempting extraction
            assert extracted is not None
        except KeyError:
            # Expected behavior
            pass

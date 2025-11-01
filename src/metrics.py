"""Image quality and watermark extraction metrics."""
import numpy as np
from skimage.metrics import structural_similarity as ssim_sk
import cv2
from typing import Optional


class WatermarkMetrics:
    """Calculate watermark quality metrics."""

    @staticmethod
    def psnr(original: np.ndarray, watermarked: np.ndarray) -> float:
        """
        Calculate Peak Signal-to-Noise Ratio in dB.

        Args:
            original: Original image
            watermarked: Watermarked image

        Returns:
            PSNR value in dB
        """
        mse = np.mean((original.astype(np.float32) - watermarked.astype(np.float32)) ** 2)

        if mse == 0:
            return float('inf')

        max_pixel = 255.0
        psnr_value = 20 * np.log10(max_pixel / np.sqrt(mse))

        return psnr_value

    @staticmethod
    def ssim(original: np.ndarray, watermarked: np.ndarray) -> float:
        """
        Calculate Structural Similarity Index.

        Args:
            original: Original image
            watermarked: Watermarked image

        Returns:
            SSIM value [0, 1]
        """
        # Convert to grayscale if needed
        if original.ndim == 3:
            original_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            watermarked_gray = cv2.cvtColor(watermarked, cv2.COLOR_RGB2GRAY)
        else:
            original_gray = original
            watermarked_gray = watermarked

        ssim_value = ssim_sk(original_gray, watermarked_gray, data_range=255)

        return ssim_value

    @staticmethod
    def ber(original_bits: np.ndarray, extracted_bits: np.ndarray) -> float:
        """
        Calculate Bit Error Rate.

        Args:
            original_bits: Original binary data (0s and 1s)
            extracted_bits: Extracted binary data

        Returns:
            BER (fraction of incorrect bits)
        """
        if original_bits.shape != extracted_bits.shape:
            raise ValueError(f"Shape mismatch: {original_bits.shape} vs {extracted_bits.shape}")

        incorrect_bits = np.sum(original_bits != extracted_bits)
        total_bits = original_bits.size

        return incorrect_bits / total_bits

    @staticmethod
    def ncc(original: np.ndarray, extracted: np.ndarray) -> float:
        """
        Calculate Normalized Cross-Correlation.

        Args:
            original: Original watermark
            extracted: Extracted watermark

        Returns:
            NCC value [-1, 1]
        """
        original_flat = original.flatten().astype(np.float32)
        extracted_flat = extracted.flatten().astype(np.float32)

        # Normalize
        orig_norm = original_flat - np.mean(original_flat)
        extr_norm = extracted_flat - np.mean(extracted_flat)

        # Calculate NCC
        numerator = np.sum(orig_norm * extr_norm)
        denominator = np.sqrt(np.sum(orig_norm ** 2) * np.sum(extr_norm ** 2))

        if denominator == 0:
            return 0.0

        ncc_value = numerator / denominator

        return ncc_value

    @staticmethod
    def qr_decode_success(qr_image: np.ndarray, expected_data: str,
                         qr_handler=None) -> bool:
        """
        Check if QR code decodes successfully and matches expected data.

        Args:
            qr_image: QR code image
            expected_data: Expected decoded string
            qr_handler: QRHandler instance (optional)

        Returns:
            True if decode successful and matches, False otherwise
        """
        if qr_handler is None:
            from qr_handler import QRHandler
            qr_handler = QRHandler()

        try:
            decoded = qr_handler.decode_qr(qr_image)
            return decoded == expected_data
        except Exception:
            return False

    @staticmethod
    def calculate_all_metrics(original_image: np.ndarray,
                              watermarked_image: np.ndarray,
                              original_watermark: Optional[np.ndarray] = None,
                              extracted_watermark: Optional[np.ndarray] = None) -> dict:
        """
        Calculate all available metrics.

        Args:
            original_image: Original host image
            watermarked_image: Watermarked image
            original_watermark: Original watermark (optional)
            extracted_watermark: Extracted watermark (optional)

        Returns:
            Dictionary with all metrics
        """
        metrics = {}

        # Image quality metrics
        metrics['psnr'] = WatermarkMetrics.psnr(original_image, watermarked_image)
        metrics['ssim'] = WatermarkMetrics.ssim(original_image, watermarked_image)

        # Watermark metrics (if watermarks provided)
        if original_watermark is not None and extracted_watermark is not None:
            # BER
            orig_bits = (original_watermark > 127).astype(np.uint8)
            extr_bits = (extracted_watermark > 127).astype(np.uint8)
            metrics['ber'] = WatermarkMetrics.ber(orig_bits, extr_bits)

            # NCC
            metrics['ncc'] = WatermarkMetrics.ncc(original_watermark, extracted_watermark)

        return metrics


if __name__ == "__main__":
    # Quick test
    print("Testing Watermark Metrics...")

    # Create test images
    original = np.random.randint(100, 200, (512, 512, 3)).astype(np.uint8)

    # Add slight noise
    noise = np.random.randn(512, 512, 3) * 2
    watermarked = np.clip(original.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Calculate metrics
    psnr_val = WatermarkMetrics.psnr(original, watermarked)
    ssim_val = WatermarkMetrics.ssim(original, watermarked)

    print(f"PSNR: {psnr_val:.2f} dB")
    print(f"SSIM: {ssim_val:.4f}")

    # Test BER
    orig_bits = np.random.randint(0, 2, 1000)
    extr_bits = orig_bits.copy()
    extr_bits[:50] = 1 - extr_bits[:50]  # Flip 50 bits

    ber_val = WatermarkMetrics.ber(orig_bits, extr_bits)
    print(f"BER: {ber_val:.4f} (expected: 0.05)")

    # Test NCC
    orig_watermark = np.random.randint(0, 256, (100, 100)).astype(np.uint8)
    extr_watermark = orig_watermark + np.random.randn(100, 100) * 5
    extr_watermark = np.clip(extr_watermark, 0, 255).astype(np.uint8)

    ncc_val = WatermarkMetrics.ncc(orig_watermark, extr_watermark)
    print(f"NCC: {ncc_val:.4f}")

    # Calculate all metrics
    all_metrics = WatermarkMetrics.calculate_all_metrics(
        original, watermarked,
        orig_watermark, extr_watermark
    )

    print("\nAll metrics:")
    for name, value in all_metrics.items():
        print(f"  {name.upper()}: {value:.4f}")

    print("\n✅ Metrics module working!")

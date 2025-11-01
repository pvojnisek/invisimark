"""DWT-DCT watermarking implementation."""
import numpy as np
import pywt
import cv2
import yaml
from typing import Tuple, Dict, List
from pathlib import Path
from datetime import datetime
from skimage.metrics import structural_similarity as ssim


class DWTDCTWatermarker:
    """DWT-DCT hybrid watermarking system."""

    def __init__(self, config_path: str = "config/watermark_config.yaml"):
        """Initialize watermarker with configuration."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        self.wavelet = config['dwt']['wavelet']
        self.dwt_level = config['dwt']['level']
        self.alpha = config['embedding']['alpha']
        self.beta = config['embedding']['beta']
        self.block_size = config['dct']['block_size']

        # Quantization step for DCT coefficients
        self.Q = 50  # Further increased for JPEG robustness

        # Pre-compute zig-zag pattern
        self.zigzag_pattern = self._create_zigzag_pattern(self.block_size)
        # Select mid-frequency positions - use 3 per block for balance of capacity/robustness
        self.embed_positions = self._get_mid_frequency_positions(self.zigzag_pattern, count=3)

    def embed(self, host_image: np.ndarray, qr_watermark: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Embed QR watermark using DWT-DCT.

        Args:
            host_image: RGB image (H x W x 3)
            qr_watermark: Binary QR code (H_qr x W_qr)

        Returns:
            (watermarked_image, metadata_dict)
        """
        # Validate inputs
        if host_image.ndim != 3 or host_image.shape[2] != 3:
            raise ValueError("Host image must be RGB (H x W x 3)")

        if qr_watermark.ndim != 2:
            raise ValueError("QR watermark must be 2D grayscale")

        original_image = host_image.copy()

        # Step 1: Convert to YCbCr and extract Y channel
        ycbcr_image = self._rgb_to_ycbcr(host_image)
        y_channel = ycbcr_image[:, :, 0].astype(np.float32)
        cb_channel = ycbcr_image[:, :, 1]
        cr_channel = ycbcr_image[:, :, 2]

        # Step 2: Apply 2-level DWT to Y channel
        coeffs = self._apply_dwt(y_channel, self.wavelet, self.dwt_level)

        # Step 3: Extract LL2 sub-band (approximation coefficients)
        ll2_band = coeffs[0].copy()

        # Step 4: Flatten QR watermark to binary bit sequence
        # Threshold QR to binary
        qr_binary = (qr_watermark > 127).astype(np.uint8)
        watermark_bits = qr_binary.flatten()

        # Step 5: Calculate capacity
        ll2_h, ll2_w = ll2_band.shape
        num_blocks_h = ll2_h // self.block_size
        num_blocks_w = ll2_w // self.block_size
        total_blocks = num_blocks_h * num_blocks_w
        bits_per_block = len(self.embed_positions)
        capacity_bits = total_blocks * bits_per_block

        if len(watermark_bits) > capacity_bits:
            # Calculate maximum QR size that would fit
            max_qr_side = int(np.sqrt(capacity_bits))
            current_qr_h, current_qr_w = qr_watermark.shape

            raise ValueError(
                f"\n{'='*70}\n"
                f"QR CODE TOO LARGE FOR WATERMARK CAPACITY\n"
                f"{'='*70}\n"
                f"Current QR size: {current_qr_h}×{current_qr_w} = {len(watermark_bits)} bits\n"
                f"Available capacity: {capacity_bits} bits\n"
                f"Maximum QR size: {max_qr_side}×{max_qr_side} pixels\n"
                f"Shortfall: {len(watermark_bits) - capacity_bits} bits\n"
                f"\n"
                f"SOLUTIONS:\n"
                f"1. Reduce QR size:\n"
                f"   qr_handler.generate_qr(data, box_size=3, border=2)\n"
                f"\n"
                f"2. Crop QR border:\n"
                f"   qr_cropped = qr_handler.crop_qr_border(qr_code)\n"
                f"\n"
                f"3. Resize QR (may reduce quality):\n"
                f"   qr_resized = qr_handler.resize_qr_to_fit(qr_code, {max_qr_side})\n"
                f"\n"
                f"4. Increase capacity (requires code changes):\n"
                f"   - Use multi-band embedding (LL2+HL2+LH2)\n"
                f"   - Increase bits per block\n"
                f"   See docs/technical_specification.md for details\n"
                f"{'='*70}\n"
            )

        # Step 6: Pad watermark bits to fill capacity
        padded_bits = np.zeros(capacity_bits, dtype=np.uint8)
        padded_bits[:len(watermark_bits)] = watermark_bits

        # Step 7: Embed watermark bits into LL2 band
        bit_idx = 0
        for block_row in range(num_blocks_h):
            for block_col in range(num_blocks_w):
                # Extract 8x8 block
                row_start = block_row * self.block_size
                col_start = block_col * self.block_size
                block = ll2_band[row_start:row_start+self.block_size,
                                col_start:col_start+self.block_size].copy()

                # Apply DCT
                dct_block = cv2.dct(block.astype(np.float32))

                # Embed bits in mid-frequency coefficients
                for pos_idx in range(len(self.embed_positions)):
                    if bit_idx < len(padded_bits):
                        pos = self.embed_positions[pos_idx]
                        bit = padded_bits[bit_idx]
                        dct_block = self._embed_bit_in_dct_coeff(dct_block, pos, bit)
                        bit_idx += 1

                # Apply inverse DCT
                idct_block = cv2.idct(dct_block)

                # Place modified block back
                ll2_band[row_start:row_start+self.block_size,
                        col_start:col_start+self.block_size] = idct_block

        # Step 8: Reconstruct Y channel using inverse DWT
        coeffs[0] = ll2_band
        y_channel_watermarked = self._apply_idwt(coeffs, self.wavelet)

        # Ensure dimensions match (pywt may add/remove pixels)
        if y_channel_watermarked.shape != y_channel.shape:
            y_channel_watermarked = cv2.resize(y_channel_watermarked,
                                              (y_channel.shape[1], y_channel.shape[0]))

        # Step 9: Combine with original Cb, Cr channels
        ycbcr_watermarked = np.stack([
            y_channel_watermarked.astype(np.uint8),
            cb_channel,
            cr_channel
        ], axis=2)

        # Step 10: Convert back to RGB
        watermarked_image = self._ycbcr_to_rgb(ycbcr_watermarked)

        # Step 11: Calculate quality metrics
        psnr_value = self._calculate_psnr(original_image, watermarked_image)
        ssim_value = self._calculate_ssim(original_image, watermarked_image)

        # Step 12: Prepare metadata
        metadata = {
            'qr_shape': qr_watermark.shape,
            'original_shape': host_image.shape,
            'watermark_bits': len(watermark_bits),
            'embedding_timestamp': datetime.now().isoformat(),
            'parameters': {
                'alpha': self.alpha,
                'wavelet': self.wavelet,
                'dwt_level': self.dwt_level,
                'block_size': self.block_size,
                'Q': self.Q
            },
            'quality_metrics': {
                'psnr': float(psnr_value),
                'ssim': float(ssim_value)
            },
            'capacity': {
                'total_bits': capacity_bits,
                'used_bits': len(watermark_bits),
                'utilization': len(watermark_bits) / capacity_bits
            }
        }

        return watermarked_image, metadata

    def extract(self, watermarked_image: np.ndarray, metadata: Dict) -> np.ndarray:
        """
        Extract watermark using DWT-DCT.

        Args:
            watermarked_image: Potentially attacked image
            metadata: Dictionary with qr_shape and other info

        Returns:
            Extracted QR code as binary image
        """
        # Load QR shape from metadata
        qr_shape = tuple(metadata['qr_shape'])
        watermark_bits = metadata['watermark_bits']

        # Step 1: Convert to YCbCr and extract Y channel
        ycbcr_image = self._rgb_to_ycbcr(watermarked_image)
        y_channel = ycbcr_image[:, :, 0].astype(np.float32)

        # Step 2: Apply 2-level DWT
        coeffs = self._apply_dwt(y_channel, self.wavelet, self.dwt_level)

        # Step 3: Extract LL2 sub-band
        ll2_band = coeffs[0]

        # Step 4: Extract bits from DCT blocks
        ll2_h, ll2_w = ll2_band.shape
        num_blocks_h = ll2_h // self.block_size
        num_blocks_w = ll2_w // self.block_size

        extracted_bits = []

        for block_row in range(num_blocks_h):
            for block_col in range(num_blocks_w):
                # Extract 8x8 block
                row_start = block_row * self.block_size
                col_start = block_col * self.block_size
                block = ll2_band[row_start:row_start+self.block_size,
                                col_start:col_start+self.block_size].copy()

                # Apply DCT
                dct_block = cv2.dct(block.astype(np.float32))

                # Extract bits from mid-frequency coefficients
                for pos_idx in range(len(self.embed_positions)):
                    pos = self.embed_positions[pos_idx]
                    bit = self._extract_bit_from_dct_coeff(dct_block, pos)
                    extracted_bits.append(bit)

        # Step 5: Take only the watermark bits (remove padding)
        extracted_bits = np.array(extracted_bits[:watermark_bits], dtype=np.uint8)

        # Step 6: Reshape to QR dimensions
        extracted_qr = extracted_bits.reshape(qr_shape)

        # Step 7: Convert to binary image (0/255)
        extracted_qr = (extracted_qr * 255).astype(np.uint8)

        return extracted_qr

    # ==================== Helper Methods ====================

    def _create_zigzag_pattern(self, size: int) -> List[Tuple[int, int]]:
        """
        Create zig-zag scan pattern for DCT coefficients.

        For 8x8 block, returns list of (row, col) tuples in zig-zag order.
        Pattern starts at (0,0) and follows zig-zag path.
        """
        pattern = []
        for diag in range(size * 2 - 1):
            if diag % 2 == 0:
                # Even diagonal: go up-right
                if diag < size:
                    row = diag
                    col = 0
                else:
                    row = size - 1
                    col = diag - size + 1

                while row >= 0 and col < size:
                    pattern.append((row, col))
                    row -= 1
                    col += 1
            else:
                # Odd diagonal: go down-left
                if diag < size:
                    row = 0
                    col = diag
                else:
                    row = diag - size + 1
                    col = size - 1

                while row < size and col >= 0:
                    pattern.append((row, col))
                    row += 1
                    col -= 1

        return pattern

    def _get_mid_frequency_positions(self, zigzag_pattern: List, count: int = 10) -> List:
        """
        Extract mid-frequency positions from zig-zag pattern.

        Positions 15-25 are mid-frequency (robust + imperceptible).
        """
        # Take positions 15 to 15+count (default 15-24, i.e., 10 positions)
        start_idx = 15
        end_idx = start_idx + count
        return zigzag_pattern[start_idx:end_idx]

    def _rgb_to_ycbcr(self, image: np.ndarray) -> np.ndarray:
        """Convert RGB to YCbCr color space."""
        # OpenCV uses BGR, so convert RGB -> BGR first
        bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        ycbcr_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2YCrCb)
        return ycbcr_image

    def _ycbcr_to_rgb(self, image: np.ndarray) -> np.ndarray:
        """Convert YCbCr back to RGB."""
        bgr_image = cv2.cvtColor(image, cv2.COLOR_YCrCb2BGR)
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        return rgb_image

    def _apply_dwt(self, channel: np.ndarray, wavelet: str, level: int) -> List:
        """
        Apply multi-level 2D DWT.

        Returns coefficients structure: [LL2, (LH2, HL2, HH2), (LH1, HL1, HH1)]
        """
        coeffs = pywt.wavedec2(channel, wavelet, level=level)
        return list(coeffs)

    def _apply_idwt(self, coeffs: List, wavelet: str) -> np.ndarray:
        """Apply inverse 2D DWT."""
        reconstructed = pywt.waverec2(coeffs, wavelet)
        # Clip to valid range
        reconstructed = np.clip(reconstructed, 0, 255)
        return reconstructed

    def _embed_bit_in_dct_coeff(self, dct_block: np.ndarray, pos: Tuple[int, int], bit: int) -> np.ndarray:
        """
        Embed single bit into DCT coefficient using quantization (EXACT copy of manual test).
        """
        row, col = pos
        coeff = dct_block[row, col]

        # Quantize to nearest Q multiple
        quantized = np.round(coeff / self.Q) * self.Q

        # Embed bit
        if bit == 1:
            dct_block[row, col] = quantized + (self.Q * self.alpha)
        else:
            dct_block[row, col] = quantized - (self.Q * self.alpha)

        return dct_block

    def _extract_bit_from_dct_coeff(self, dct_block: np.ndarray, pos: Tuple[int, int]) -> int:
        """
        Extract bit from DCT coefficient (EXACT copy of manual test).
        """
        row, col = pos
        coeff = dct_block[row, col]

        # Find candidates (same as manual test)
        lower = np.floor(coeff / self.Q) * self.Q
        upper = lower + self.Q
        candidates = [
            (lower - self.Q * self.alpha, 0),
            (lower + self.Q * self.alpha, 1),
            (upper - self.Q * self.alpha, 0),
            (upper + self.Q * self.alpha, 1)
        ]

        # Find closest
        min_dist = min(abs(coeff - val) for val, _ in candidates)
        bit = [b for val, b in candidates if abs(coeff - val) == min_dist][0]

        return bit

    def _calculate_psnr(self, original: np.ndarray, watermarked: np.ndarray) -> float:
        """Calculate Peak Signal-to-Noise Ratio."""
        mse = np.mean((original.astype(np.float32) - watermarked.astype(np.float32)) ** 2)
        if mse == 0:
            return float('inf')
        max_pixel = 255.0
        psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
        return psnr

    def _calculate_ssim(self, original: np.ndarray, watermarked: np.ndarray) -> float:
        """Calculate Structural Similarity Index."""
        # Convert to grayscale for SSIM calculation
        if original.ndim == 3:
            original_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            watermarked_gray = cv2.cvtColor(watermarked, cv2.COLOR_RGB2GRAY)
        else:
            original_gray = original
            watermarked_gray = watermarked

        ssim_value = ssim(original_gray, watermarked_gray, data_range=255)
        return ssim_value


if __name__ == "__main__":
    # Quick test
    from qr_handler import QRHandler

    print("Testing DWT-DCT Watermarker...")

    # Load a test image
    test_image_path = "data/input_images/34c835a407496b71349ea58d6beed869.jpg"
    host_image = cv2.imread(test_image_path)
    host_image = cv2.cvtColor(host_image, cv2.COLOR_BGR2RGB)

    print(f"Host image shape: {host_image.shape}")

    # Generate QR code
    qr_handler = QRHandler()
    qr_data = "Owner: John Doe | Date: 2025-11-01 | Test: Basic"
    qr_code = qr_handler.generate_qr(qr_data)
    print(f"QR code shape: {qr_code.shape}")

    # Embed watermark
    watermarker = DWTDCTWatermarker()
    watermarked_image, metadata = watermarker.embed(host_image, qr_code)

    print(f"\nEmbedding complete!")
    print(f"PSNR: {metadata['quality_metrics']['psnr']:.2f} dB")
    print(f"SSIM: {metadata['quality_metrics']['ssim']:.4f}")
    print(f"Capacity utilization: {metadata['capacity']['utilization']*100:.1f}%")

    # Extract watermark
    extracted_qr = watermarker.extract(watermarked_image, metadata)
    print(f"\nExtracted QR shape: {extracted_qr.shape}")

    # Decode QR
    decoded_data = qr_handler.decode_qr(extracted_qr)
    print(f"Decoded data: {decoded_data}")

    if decoded_data == qr_data:
        print("\n✅ SUCCESS: QR code correctly embedded and extracted!")
    else:
        print("\n❌ FAILURE: QR decode mismatch")

    # Save results
    cv2.imwrite("data/output/test_watermarked.jpg", cv2.cvtColor(watermarked_image, cv2.COLOR_RGB2BGR))
    cv2.imwrite("data/output/test_extracted_qr.png", extracted_qr)
    print("\nResults saved to data/output/")

#!/usr/bin/env python3
"""
InvisiMark - Basic Usage Example

This example demonstrates the fundamental workflow:
1. Load an image
2. Generate a QR code
3. Embed the watermark
4. Extract and verify the watermark
"""
import sys
sys.path.insert(0, '../src')

import cv2
from qr_handler import QRHandler
from dwt_dct_watermarker import DWTDCTWatermarker

print("="*70)
print("InvisiMark - Basic Usage Example")
print("="*70)
print()

# Step 1: Load your image
print("Step 1: Loading image...")
image_path = '../data/input_images/34c835a407496b71349ea58d6beed869.jpg'
host_image = cv2.imread(image_path)
host_image_rgb = cv2.cvtColor(host_image, cv2.COLOR_BGR2RGB)
print(f"  ✓ Loaded: {host_image_rgb.shape[1]}x{host_image_rgb.shape[0]} pixels")
print()

# Step 2: Generate QR code with your data
print("Step 2: Generating QR code...")
qr_handler = QRHandler()
qr_data = "Owner: John Doe | Copyright 2024"
qr_code = qr_handler.generate_qr(
    qr_data,
    box_size=3,  # Smaller box_size = smaller QR (must fit in 191x191)
    border=2
)
print(f"  ✓ QR code generated: {qr_code.shape[0]}x{qr_code.shape[1]} pixels")
print(f"  ✓ Data: {qr_data}")
print()

# Step 3: Embed watermark into image
print("Step 3: Embedding watermark...")
watermarker = DWTDCTWatermarker(config_path='../config/watermark_config.yaml')
watermarked_image, metadata = watermarker.embed(host_image_rgb, qr_code)

psnr = metadata['quality_metrics']['psnr']
ssim = metadata['quality_metrics']['ssim']
utilization = metadata['capacity']['utilization'] * 100

print(f"  ✓ Watermark embedded successfully!")
print(f"  ✓ Quality metrics:")
print(f"      PSNR: {psnr:.2f} dB (higher is better, target >40)")
print(f"      SSIM: {ssim:.4f} (closer to 1 is better, target >0.95)")
print(f"  ✓ Capacity utilization: {utilization:.1f}%")
print()

# Step 4: Extract watermark
print("Step 4: Extracting watermark...")
extracted_qr = watermarker.extract(watermarked_image, metadata)
decoded_data = qr_handler.decode_qr(extracted_qr)

print(f"  ✓ Watermark extracted!")
print(f"  ✓ Decoded data: {decoded_data}")
print()

# Step 5: Verify
print("Step 5: Verification...")
if decoded_data == qr_data:
    print("  ✅ SUCCESS! Watermark correctly embedded and extracted.")
else:
    print("  ❌ FAILED! Decoded data doesn't match original.")
print()

# Optional: Save results
print("Saving results...")
output_dir = '../data/output'
cv2.imwrite(f'{output_dir}/example_watermarked.jpg',
            cv2.cvtColor(watermarked_image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(f'{output_dir}/example_extracted_qr.png', extracted_qr)
print(f"  ✓ Watermarked image: {output_dir}/example_watermarked.jpg")
print(f"  ✓ Extracted QR: {output_dir}/example_extracted_qr.png")
print()

print("="*70)
print("Example complete!")
print("="*70)

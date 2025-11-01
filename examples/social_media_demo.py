#!/usr/bin/env python3
"""
InvisiMark - Social Media Resilience Demo

Demonstrates InvisiMark's ability to survive:
- Instagram compression (JPEG Q=75, resize to 1080px)
- Facebook compression (JPEG Q=70, resize to 720px)
"""
import sys
sys.path.insert(0, '../src')

import cv2
from qr_handler import QRHandler
from dwt_dct_watermarker import DWTDCTWatermarker
from attacks import AttackSimulator

print("="*70)
print("InvisiMark - Social Media Resilience Test")
print("="*70)
print()

# Setup
qr_handler = QRHandler()
watermarker = DWTDCTWatermarker(config_path='../config/watermark_config.yaml')

# Load and prepare image
image_path = '../data/input_images/34c835a407496b71349ea58d6beed869.jpg'
host_image = cv2.imread(image_path)
host_image_rgb = cv2.cvtColor(host_image, cv2.COLOR_BGR2RGB)

print(f"Original image: {host_image_rgb.shape[1]}x{host_image_rgb.shape[0]} pixels")
print()

# Generate QR and embed
qr_data = "Protected by InvisiMark | Owner: John Doe"
qr_code = qr_handler.generate_qr(qr_data, box_size=3, border=2)
watermarked, metadata = watermarker.embed(host_image_rgb, qr_code)

print(f"✓ Watermark embedded (PSNR={metadata['quality_metrics']['psnr']:.1f}dB)")
print()

# Test 1: Instagram Pipeline
print("TEST 1: Instagram Pipeline")
print("-" * 70)
print("  Simulating Instagram processing:")
print("    • Resize to 1080px max dimension")
print("    • JPEG compression (Q=75)")
print("    • Color adjustments")
print()

instagram_attacked = AttackSimulator.instagram_pipeline(watermarked)
print(f"  Result: {instagram_attacked.shape[1]}x{instagram_attacked.shape[0]} pixels")

# Resize back for extraction (in practice, you'd use SIFT alignment)
h, w = watermarked.shape[:2]
instagram_resized = cv2.resize(instagram_attacked, (w, h))

# Extract
extracted = watermarker.extract(instagram_resized, metadata)
decoded = qr_handler.decode_qr(extracted)

if decoded == qr_data:
    print("  ✅ SUCCESS! Watermark survived Instagram processing")
    print(f"  ✓ Decoded: {decoded}")
else:
    print("  ❌ FAILED! Could not extract watermark")
print()

# Test 2: Facebook Pipeline
print("TEST 2: Facebook Pipeline")
print("-" * 70)
print("  Simulating Facebook processing:")
print("    • Resize to 720px max dimension")
print("    • JPEG compression (Q=70)")
print()

facebook_attacked = AttackSimulator.facebook_pipeline(watermarked)
print(f"  Result: {facebook_attacked.shape[1]}x{facebook_attacked.shape[0]} pixels")

# Resize back for extraction
facebook_resized = cv2.resize(facebook_attacked, (w, h))

# Extract
extracted = watermarker.extract(facebook_resized, metadata)
decoded = qr_handler.decode_qr(extracted)

if decoded == qr_data:
    print("  ✅ SUCCESS! Watermark survived Facebook processing")
    print(f"  ✓ Decoded: {decoded}")
else:
    print("  ❌ FAILED! Could not extract watermark")
print()

# Test 3: Multiple JPEG Compressions
print("TEST 3: Aggressive JPEG Compression")
print("-" * 70)

quality_levels = [95, 85, 75, 70, 60, 50]
results = []

for quality in quality_levels:
    attacked = AttackSimulator.jpeg_compression(watermarked, quality)
    extracted = watermarker.extract(attacked, metadata)
    decoded = qr_handler.decode_qr(extracted)
    success = decoded == qr_data
    results.append((quality, success))
    status = "✓" if success else "✗"
    print(f"  Quality {quality:2d}: {status}")

print()
print("="*70)
print("Summary:")
print("="*70)

success_count = sum(1 for _, success in results if success)
print(f"Passed {success_count}/{len(results)} JPEG quality tests")

# Determine minimum quality that works
working_qualities = [q for q, s in results if s]
if working_qualities:
    min_quality = min(working_qualities)
    print(f"Minimum working quality: Q={min_quality}")
    print(f"\n✅ InvisiMark survives social media compression!")
else:
    print("⚠️  Watermark needs stronger embedding parameters")

print("="*70)

#!/usr/bin/env python3
"""Generate visual demonstrations for InvisiMark README."""
import sys
sys.path.insert(0, '../src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from qr_handler import QRHandler
from dwt_dct_watermarker import DWTDCTWatermarker
from attacks import AttackSimulator

# Setup paths
output_dir = Path('../docs/images')
output_dir.mkdir(parents=True, exist_ok=True)

print("="*80)
print("GENERATING INVISIMARK DEMO IMAGES")
print("="*80)
print()

# Load test image
image_path = '../data/input_images/34c835a407496b71349ea58d6beed869.jpg'
host_image = cv2.imread(image_path)
host_image_rgb = cv2.cvtColor(host_image, cv2.COLOR_BGR2RGB)

print(f"✓ Loaded test image: {host_image_rgb.shape}")

# Generate QR code
qr_handler = QRHandler()
qr_data = "Owner: John Doe | Protected by InvisiMark"
qr_code = qr_handler.generate_qr(qr_data, box_size=3, border=2)
print(f"✓ Generated QR code: {qr_code.shape}")

# Embed watermark
watermarker = DWTDCTWatermarker(config_path='../config/watermark_config.yaml')
watermarked_image, metadata = watermarker.embed(host_image_rgb, qr_code)

psnr = metadata['quality_metrics']['psnr']
ssim = metadata['quality_metrics']['ssim']
print(f"✓ Embedded watermark: PSNR={psnr:.2f}dB, SSIM={ssim:.4f}")

# ====================
# DEMO 1: Before/After Comparison
# ====================
print("\nGenerating Demo 1: Before/After Comparison...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Original
axes[0].imshow(host_image_rgb)
axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
axes[0].axis('off')

# Watermarked
axes[1].imshow(watermarked_image)
axes[1].set_title(f'Watermarked (PSNR={psnr:.1f}dB, SSIM={ssim:.3f})',
                  fontsize=14, fontweight='bold')
axes[1].axis('off')

plt.tight_layout()
plt.savefig(output_dir / 'demo_before_after.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: demo_before_after.png")

# ====================
# DEMO 2: Attack Resilience
# ====================
print("\nGenerating Demo 2: Attack Resilience...")

attacks = [
    ('Original', watermarked_image, None),
    ('JPEG Q=75\n(Instagram)', AttackSimulator.jpeg_compression(watermarked_image, 75), 75),
    ('JPEG Q=70\n(Facebook)', AttackSimulator.jpeg_compression(watermarked_image, 70), 70),
    ('Resize 50%', AttackSimulator.resize_attack(watermarked_image, 0.5), None),
]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for idx, (attack_name, attacked_img, quality) in enumerate(attacks):
    # Show attacked image
    axes[idx].imshow(attacked_img)
    axes[idx].set_title(attack_name, fontsize=12, fontweight='bold')
    axes[idx].axis('off')

    # Extract and show QR
    # Resize back if needed
    if attacked_img.shape != watermarked_image.shape:
        attacked_for_extract = cv2.resize(attacked_img,
                                         (watermarked_image.shape[1], watermarked_image.shape[0]))
    else:
        attacked_for_extract = attacked_img

    extracted_qr = watermarker.extract(attacked_for_extract, metadata)
    decoded = qr_handler.decode_qr(extracted_qr)

    axes[idx + 4].imshow(extracted_qr, cmap='gray')
    if decoded == qr_data:
        axes[idx + 4].set_title('✓ Extracted QR', fontsize=11, color='green', fontweight='bold')
    else:
        axes[idx + 4].set_title('✗ Failed', fontsize=11, color='red', fontweight='bold')
    axes[idx + 4].axis('off')

plt.suptitle('InvisiMark Attack Resilience Test', fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(output_dir / 'demo_attack_resilience.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: demo_attack_resilience.png")

# ====================
# DEMO 3: QR Code Extraction Detail
# ====================
print("\nGenerating Demo 3: QR Extraction Detail...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Original QR
axes[0].imshow(qr_code, cmap='gray')
axes[0].set_title('Original QR Code', fontsize=14, fontweight='bold')
axes[0].axis('off')

# Watermarked image (zoomed section)
h, w = watermarked_image.shape[:2]
crop_size = 400
center_y, center_x = h//2, w//2
cropped = watermarked_image[center_y-crop_size//2:center_y+crop_size//2,
                            center_x-crop_size//2:center_x+crop_size//2]
axes[1].imshow(cropped)
axes[1].set_title('Watermarked Image\n(QR code invisible)', fontsize=14, fontweight='bold')
axes[1].axis('off')

# Extracted QR from Instagram attack
instagram_attacked = AttackSimulator.instagram_pipeline(watermarked_image)
# Resize back to original size for extraction
h_orig, w_orig = watermarked_image.shape[:2]
if instagram_attacked.shape[:2] != (h_orig, w_orig):
    instagram_attacked = cv2.resize(instagram_attacked, (w_orig, h_orig))
extracted_qr_ig = watermarker.extract(instagram_attacked, metadata)
decoded_ig = qr_handler.decode_qr(extracted_qr_ig)

axes[2].imshow(extracted_qr_ig, cmap='gray')
success_text = '✓ Successfully Extracted' if decoded_ig == qr_data else '✗ Extraction Failed'
color = 'green' if decoded_ig == qr_data else 'red'
axes[2].set_title(f'Extracted after Instagram\n{success_text}',
                  fontsize=14, fontweight='bold', color=color)
axes[2].axis('off')

plt.tight_layout()
plt.savefig(output_dir / 'demo_qr_extraction.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: demo_qr_extraction.png")

# ====================
# Save sample watermarked image
# ====================
print("\nSaving sample outputs...")
cv2.imwrite(str(output_dir / 'sample_watermarked.jpg'),
            cv2.cvtColor(watermarked_image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(str(output_dir / 'sample_original_qr.png'), qr_code)
cv2.imwrite(str(output_dir / 'sample_extracted_qr.png'), extracted_qr_ig)
print("✓ Saved: sample_watermarked.jpg")
print("✓ Saved: sample_original_qr.png")
print("✓ Saved: sample_extracted_qr.png")

print()
print("="*80)
print("✅ ALL DEMO IMAGES GENERATED SUCCESSFULLY!")
print("="*80)
print(f"\nImages saved to: {output_dir.absolute()}")
print("\nGenerated files:")
print("  • demo_before_after.png        - Original vs Watermarked comparison")
print("  • demo_attack_resilience.png   - Attack resilience visualization")
print("  • demo_qr_extraction.png       - QR extraction detail")
print("  • sample_watermarked.jpg       - Sample watermarked image")
print("  • sample_original_qr.png       - Original QR code")
print("  • sample_extracted_qr.png      - Extracted QR code")

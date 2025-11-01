#!/usr/bin/env python3
"""
Command-line interface for the DWT-DCT-SIFT Watermarking System.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import cv2
import numpy as np

from src.qr_handler import QRHandler
from src.dwt_dct_watermarker import DWTDCTWatermarker
from src.sift_aligner import SIFTAligner
from src.attacks import AttackSimulator
from src.visualizer import WatermarkVisualizer
from src.metrics import WatermarkMetrics


class WatermarkCLI:
    """Command-line interface for watermarking operations."""

    def __init__(self):
        self.qr_handler = QRHandler()
        self.watermarker = DWTDCTWatermarker()
        self.aligner = SIFTAligner()
        self.visualizer = WatermarkVisualizer()
        self.metrics = WatermarkMetrics()

    def embed(self, args) -> int:
        """Embed watermark into image."""
        try:
            print(f"📖 Reading image: {args.input}")
            img = cv2.imread(args.input)
            if img is None:
                print(f"❌ Error: Could not read image {args.input}")
                return 1

            print(f"🔢 Generating QR code from: {args.message}")
            qr_params = {}
            if args.qr_version:
                qr_params['version'] = args.qr_version
            if args.qr_box_size:
                qr_params['box_size'] = args.qr_box_size
            if args.qr_border:
                qr_params['border'] = args.qr_border

            qr_code = self.qr_handler.generate_qr(args.message, **qr_params)

            print(f"💧 Embedding watermark...")
            watermarked, metadata = self.watermarker.embed(img, qr_code)

            # Calculate metrics
            psnr = WatermarkMetrics.psnr(img, watermarked)
            ssim = WatermarkMetrics.ssim(img, watermarked)

            print(f"💾 Saving watermarked image: {args.output}")
            cv2.imwrite(args.output, watermarked)

            # Save metadata if requested
            if args.metadata:
                metadata_path = Path(args.output).with_suffix('.json')
                with open(metadata_path, 'w') as f:
                    # Convert numpy types to Python types for JSON
                    json_metadata = {
                        k: (int(v) if isinstance(v, (np.integer, np.int64)) else
                            float(v) if isinstance(v, (np.floating, np.float64)) else
                            v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in metadata.items()
                    }
                    json.dump(json_metadata, f, indent=2)
                print(f"📄 Metadata saved: {metadata_path}")

            print(f"✅ Success!")
            print(f"   PSNR: {psnr:.2f} dB")
            print(f"   SSIM: {ssim:.4f}")
            print(f"   QR Shape: {metadata['qr_shape']}")
            print(f"   Capacity Used: {metadata['capacity']['utilization']:.1%}")

            return 0

        except Exception as e:
            print(f"❌ Error during embedding: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            return 1

    def extract(self, args) -> int:
        """Extract watermark from image."""
        try:
            print(f"📖 Reading watermarked image: {args.input}")
            watermarked = cv2.imread(args.input)
            if watermarked is None:
                print(f"❌ Error: Could not read image {args.input}")
                return 1

            # Load metadata
            metadata = None
            if args.metadata:
                metadata_path = Path(args.metadata)
            else:
                metadata_path = Path(args.input).with_suffix('.json')

            if metadata_path.exists():
                print(f"📄 Loading metadata: {metadata_path}")
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
            else:
                print(f"⚠️  Warning: No metadata found. Using default QR shape.")

            # SIFT alignment if original image provided
            if args.original:
                print(f"🔍 Performing SIFT alignment...")
                original = cv2.imread(args.original)
                if original is None:
                    print(f"❌ Error: Could not read original image {args.original}")
                    return 1

                # Detect keypoints
                original_kp, original_desc = self.aligner.detect_and_compute(original)
                watermarked_kp, watermarked_desc = self.aligner.detect_and_compute(watermarked)

                # Align
                watermarked = self.aligner.align_images(
                    original, original_kp, original_desc,
                    watermarked, watermarked_kp, watermarked_desc
                )
                print(f"✅ Alignment complete")

            print(f"🔍 Extracting watermark...")
            extracted_qr = self.watermarker.extract(watermarked, metadata)

            print(f"📖 Decoding QR code...")
            decoded = self.qr_handler.decode_qr(extracted_qr)

            if decoded:
                print(f"✅ Success! Extracted message:")
                print(f"   {decoded}")

                # Save extracted QR if requested
                if args.output:
                    cv2.imwrite(args.output, extracted_qr)
                    print(f"💾 Extracted QR saved: {args.output}")

                # Calculate BER if original QR provided
                if args.original_qr:
                    original_qr = cv2.imread(args.original_qr, cv2.IMREAD_GRAYSCALE)
                    if original_qr is not None:
                        # Convert to binary for BER calculation
                        orig_bits = (original_qr // 128).astype(np.uint8)
                        extr_bits = (extracted_qr // 128).astype(np.uint8)
                        ber = WatermarkMetrics.ber(orig_bits, extr_bits)
                        print(f"   BER: {ber:.2%}")

                return 0
            else:
                print(f"❌ Failed to decode QR code")
                if args.output:
                    cv2.imwrite(args.output, extracted_qr)
                    print(f"💾 Extracted QR saved (but not decodable): {args.output}")
                return 1

        except Exception as e:
            print(f"❌ Error during extraction: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            return 1

    def test(self, args) -> int:
        """Run robustness tests on watermarked image."""
        try:
            print(f"📖 Reading images...")
            original = cv2.imread(args.original)
            watermarked = cv2.imread(args.watermarked)

            if original is None or watermarked is None:
                print(f"❌ Error: Could not read images")
                return 1

            # Load metadata
            metadata_path = Path(args.watermarked).with_suffix('.json')
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
            else:
                print(f"❌ Error: Metadata not found at {metadata_path}")
                return 1

            print(f"🧪 Running robustness tests...")
            attack_sim = AttackSimulator()

            # Define attacks to test
            attacks = {
                'No Attack': lambda img: img,
            }

            if not args.quick:
                attacks.update({
                    'JPEG Q=95': lambda img: attack_sim.jpeg_compression(img, quality=95),
                    'JPEG Q=75': lambda img: attack_sim.jpeg_compression(img, quality=75),
                    'JPEG Q=60': lambda img: attack_sim.jpeg_compression(img, quality=60),
                    'Resize 50%': lambda img: attack_sim.resize_attack(img, scale=0.5),
                    'Rotation 5°': lambda img: attack_sim.rotation_attack(img, angle=5),
                })

            # Run tests
            results = []
            for attack_name, attack_fn in attacks.items():
                print(f"  Testing: {attack_name}...")

                attacked = attack_fn(watermarked.copy())
                extracted_qr = self.watermarker.extract(attacked, metadata)
                decoded = self.qr_handler.decode_qr(extracted_qr)

                # Calculate original QR for BER (resize to match extracted)
                if decoded:
                    original_qr = self.qr_handler.generate_qr(decoded)
                    # Resize to match extracted shape
                    if original_qr.shape != extracted_qr.shape:
                        original_qr = cv2.resize(original_qr, (extracted_qr.shape[1], extracted_qr.shape[0]),
                                                interpolation=cv2.INTER_NEAREST)

                    # Convert to binary for BER calculation
                    orig_bits = (original_qr // 128).astype(np.uint8)
                    extr_bits = (extracted_qr // 128).astype(np.uint8)
                    ber = WatermarkMetrics.ber(orig_bits, extr_bits)
                else:
                    # If decode failed, set BER to 100%
                    ber = 1.0

                results.append({
                    'attack': attack_name,
                    'passed': decoded is not None,
                    'ber': ber,
                    'qr_decoded': decoded is not None,
                    'notes': 'Perfect extraction' if ber < 0.01 else
                             'BER too high' if ber > 0.05 else
                             'Minor errors'
                })

                status = "✅ PASS" if decoded else "❌ FAIL"
                print(f"    {status} - BER: {ber:.2%}")

            # Calculate summary metrics
            psnr = WatermarkMetrics.psnr(original, watermarked)
            ssim = WatermarkMetrics.ssim(original, watermarked)
            passed_count = sum(1 for r in results if r['passed'])

            print(f"\n📊 Summary:")
            print(f"   PSNR: {psnr:.2f} dB")
            print(f"   SSIM: {ssim:.4f}")
            print(f"   Tests Passed: {passed_count}/{len(results)}")

            # Generate HTML report if requested
            if args.report:
                print(f"\n📄 Generating HTML report...")

                # Create visualizations
                viz_dir = Path(args.report).parent
                viz_dir.mkdir(parents=True, exist_ok=True)

                # Comparison grid
                attacked_img = attacks['JPEG Q=75'](watermarked) if 'JPEG Q=75' in attacks else watermarked
                extracted_qr = self.watermarker.extract(attacked_img, metadata)

                viz_metrics = {'psnr': psnr, 'ssim': ssim}
                attack_name = 'JPEG Q=75' if 'JPEG Q=75' in attacks else 'No Attack'

                self.visualizer.create_comparison_grid(
                    original, watermarked, attacked_img, extracted_qr,
                    viz_metrics,
                    attack_name,
                    str(viz_dir / 'viz_comparison.png')
                )

                self.visualizer.show_difference_map(
                    original, watermarked,
                    str(viz_dir / 'viz_difference.png')
                )

                self.visualizer.plot_robustness_heatmap(
                    results,
                    str(viz_dir / 'viz_robustness.png')
                )

                # Generate report
                report_data = {
                    'summary': {
                        'psnr': psnr,
                        'ssim': ssim,
                        'ber_no_attack': results[0]['ber'],
                        'tests_passed': passed_count,
                        'tests_total': len(results)
                    },
                    'tests': results,
                    'images': {}
                }
                self.visualizer.generate_html_report(report_data, args.report)

                print(f"✅ Report saved: {args.report}")

            return 0

        except Exception as e:
            print(f"❌ Error during testing: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            return 1

    def batch(self, args) -> int:
        """Batch process multiple images."""
        try:
            input_dir = Path(args.input_dir)
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            # Find all images
            image_files = list(input_dir.glob('*.jpg')) + \
                         list(input_dir.glob('*.jpeg')) + \
                         list(input_dir.glob('*.png'))

            if not image_files:
                print(f"❌ No images found in {input_dir}")
                return 1

            print(f"📦 Processing {len(image_files)} images...")

            success_count = 0
            for i, img_path in enumerate(image_files, 1):
                print(f"\n[{i}/{len(image_files)}] {img_path.name}")

                try:
                    img = cv2.imread(str(img_path))
                    if img is None:
                        print(f"  ⚠️  Skipping (could not read)")
                        continue

                    # Generate unique message for each image
                    message = f"{args.message}_{img_path.stem}" if args.message else img_path.stem
                    qr_code = self.qr_handler.generate_qr(message, box_size=3, border=2)

                    watermarked, metadata = self.watermarker.embed(img, qr_code)

                    output_path = output_dir / f"{img_path.stem}_watermarked{img_path.suffix}"
                    cv2.imwrite(str(output_path), watermarked)

                    # Save metadata
                    metadata_path = output_path.with_suffix('.json')
                    with open(metadata_path, 'w') as f:
                        json_metadata = {
                            k: (int(v) if isinstance(v, (np.integer, np.int64)) else
                                float(v) if isinstance(v, (np.floating, np.float64)) else
                                v.tolist() if isinstance(v, np.ndarray) else v)
                            for k, v in metadata.items()
                        }
                        json.dump(json_metadata, f, indent=2)

                    print(f"  ✅ Saved to {output_path.name}")
                    success_count += 1

                except Exception as e:
                    print(f"  ❌ Error: {e}")

            print(f"\n✅ Batch complete: {success_count}/{len(image_files)} successful")
            return 0 if success_count > 0 else 1

        except Exception as e:
            print(f"❌ Error during batch processing: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            return 1


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='DWT-DCT-SIFT Watermarking System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Embed watermark
  %(prog)s embed -i input.jpg -o watermarked.jpg -m "Copyright 2025"

  # Extract watermark
  %(prog)s extract -i watermarked.jpg

  # Extract with SIFT alignment
  %(prog)s extract -i watermarked.jpg --original input.jpg

  # Run robustness tests
  %(prog)s test --original input.jpg --watermarked watermarked.jpg --report report.html

  # Batch process
  %(prog)s batch -i ./images -o ./watermarked -m "Copyright"
        """
    )

    parser.add_argument('-v', '--verbose', action='store_true',
                       help='Enable verbose output')

    subparsers = parser.add_subparsers(dest='command', required=True)

    # Embed command
    embed_parser = subparsers.add_parser('embed', help='Embed watermark into image')
    embed_parser.add_argument('-i', '--input', required=True,
                            help='Input image path')
    embed_parser.add_argument('-o', '--output', required=True,
                            help='Output watermarked image path')
    embed_parser.add_argument('-m', '--message', required=True,
                            help='Message to embed in QR code')
    embed_parser.add_argument('--metadata', action='store_true',
                            help='Save metadata JSON file')
    embed_parser.add_argument('--qr-version', type=int,
                            help='QR code version (default: auto)')
    embed_parser.add_argument('--qr-box-size', type=int,
                            help='QR code box size (default: 10)')
    embed_parser.add_argument('--qr-border', type=int,
                            help='QR code border (default: 4)')

    # Extract command
    extract_parser = subparsers.add_parser('extract', help='Extract watermark from image')
    extract_parser.add_argument('-i', '--input', required=True,
                              help='Watermarked image path')
    extract_parser.add_argument('-o', '--output',
                              help='Output extracted QR code path')
    extract_parser.add_argument('--metadata',
                              help='Metadata JSON file path (default: same as input)')
    extract_parser.add_argument('--original',
                              help='Original image for SIFT alignment')
    extract_parser.add_argument('--original-qr',
                              help='Original QR code for BER calculation')

    # Test command
    test_parser = subparsers.add_parser('test', help='Run robustness tests')
    test_parser.add_argument('--original', required=True,
                           help='Original image path')
    test_parser.add_argument('--watermarked', required=True,
                           help='Watermarked image path')
    test_parser.add_argument('--report',
                           help='Output HTML report path')
    test_parser.add_argument('--quick', action='store_true',
                           help='Run only basic tests')

    # Batch command
    batch_parser = subparsers.add_parser('batch', help='Batch process images')
    batch_parser.add_argument('-i', '--input-dir', required=True,
                            help='Input directory')
    batch_parser.add_argument('-o', '--output-dir', required=True,
                            help='Output directory')
    batch_parser.add_argument('-m', '--message',
                            help='Base message for QR codes (image name will be appended)')

    args = parser.parse_args()

    cli = WatermarkCLI()

    # Route to appropriate handler
    if args.command == 'embed':
        return cli.embed(args)
    elif args.command == 'extract':
        return cli.extract(args)
    elif args.command == 'test':
        return cli.test(args)
    elif args.command == 'batch':
        return cli.batch(args)
    else:
        parser.print_help()
        return 1


if __name__ == '__main__':
    sys.exit(main())

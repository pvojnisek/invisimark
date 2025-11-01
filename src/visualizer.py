"""Visualization and reporting tools."""
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import cv2
from pathlib import Path
import json
from typing import Dict, List, Optional
from datetime import datetime


class WatermarkVisualizer:
    """Create visualizations for watermark analysis."""

    @staticmethod
    def create_comparison_grid(original: np.ndarray,
                               watermarked: np.ndarray,
                               attacked: Optional[np.ndarray],
                               extracted_qr: np.ndarray,
                               metrics: Dict,
                               attack_name: str = "No Attack",
                               output_path: str = "comparison.png"):
        """
        Create 2×2 comparison grid.

        Shows:
        - Original image
        - Watermarked image (with PSNR/SSIM)
        - Attacked image
        - Extracted QR code (with decode status)
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))

        # Original
        axes[0, 0].imshow(original)
        axes[0, 0].set_title("Original Image", fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')

        # Watermarked
        axes[0, 1].imshow(watermarked)
        psnr = metrics.get('psnr', 0)
        ssim = metrics.get('ssim', 0)
        axes[0, 1].set_title(f"Watermarked\nPSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}",
                            fontsize=14, fontweight='bold')
        axes[0, 1].axis('off')

        # Attacked
        if attacked is not None:
            axes[1, 0].imshow(attacked)
            axes[1, 0].set_title(f"After Attack: {attack_name}", fontsize=14, fontweight='bold')
        else:
            axes[1, 0].text(0.5, 0.5, "No Attack Applied", ha='center', va='center',
                          fontsize=16, transform=axes[1, 0].transAxes)
        axes[1, 0].axis('off')

        # Extracted QR
        axes[1, 1].imshow(extracted_qr, cmap='gray')
        decode_status = metrics.get('qr_decoded', False)
        decoded_data = metrics.get('decoded_data', 'Failed')
        ber = metrics.get('ber', 0)

        title = f"Extracted QR Code\n"
        if decode_status:
            title += f"✅ Decoded: {decoded_data}\nBER: {ber*100:.2f}%"
        else:
            title += f"❌ Decode Failed\nBER: {ber*100:.2f}%"

        axes[1, 1].set_title(title, fontsize=14, fontweight='bold',
                           color='green' if decode_status else 'red')
        axes[1, 1].axis('off')

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    @staticmethod
    def show_difference_map(original: np.ndarray,
                           watermarked: np.ndarray,
                           output_path: str = "difference_map.png",
                           amplification: int = 10):
        """Show amplified difference between original and watermarked."""
        # Calculate difference
        diff = np.abs(original.astype(np.float32) - watermarked.astype(np.float32))

        # Amplify
        diff_amplified = np.clip(diff * amplification, 0, 255).astype(np.uint8)

        # Convert to grayscale for visualization
        if diff_amplified.ndim == 3:
            diff_gray = cv2.cvtColor(diff_amplified, cv2.COLOR_RGB2GRAY)
        else:
            diff_gray = diff_amplified

        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Original
        axes[0].imshow(original)
        axes[0].set_title("Original", fontsize=14, fontweight='bold')
        axes[0].axis('off')

        # Watermarked
        axes[1].imshow(watermarked)
        axes[1].set_title("Watermarked", fontsize=14, fontweight='bold')
        axes[1].axis('off')

        # Difference
        im = axes[2].imshow(diff_gray, cmap='hot')
        axes[2].set_title(f"Difference (×{amplification})", fontsize=14, fontweight='bold')
        axes[2].axis('off')
        plt.colorbar(im, ax=axes[2], fraction=0.046)

        # Add statistics
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        stats_text = f"Max diff: {max_diff:.2f}\nMean diff: {mean_diff:.2f}"
        axes[2].text(0.02, 0.98, stats_text, transform=axes[2].transAxes,
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    @staticmethod
    def plot_robustness_heatmap(test_results: Dict,
                                output_path: str = "robustness_heatmap.png"):
        """
        Create heatmap of attack success rates.

        test_results format:
        {
            'jpeg_75': {'success': True, 'ber': 0.05},
            'jpeg_60': {'success': False, 'ber': 0.15},
            ...
        }
        """
        if not test_results:
            print("No test results to plot")
            return None

        # Extract attack names and success rates
        attacks = list(test_results.keys())
        success_rates = [100 if res['success'] else 0 for res in test_results.values()]
        bers = [res['ber'] * 100 for res in test_results.values()]

        # Create bar plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

        # Success rate bars
        colors = ['green' if s else 'red' for s in success_rates]
        ax1.barh(attacks, success_rates, color=colors, alpha=0.7)
        ax1.set_xlabel('Success Rate (%)', fontsize=12, fontweight='bold')
        ax1.set_title('QR Decode Success by Attack Type', fontsize=14, fontweight='bold')
        ax1.set_xlim(0, 105)
        ax1.grid(axis='x', alpha=0.3)

        # BER bars
        ber_colors = ['green' if ber < 5 else 'orange' if ber < 10 else 'red' for ber in bers]
        ax2.barh(attacks, bers, color=ber_colors, alpha=0.7)
        ax2.set_xlabel('Bit Error Rate (%)', fontsize=12, fontweight='bold')
        ax2.set_title('BER by Attack Type', fontsize=14, fontweight='bold')
        ax2.axvline(x=7, color='blue', linestyle='--', label='QR-L limit (7%)')
        ax2.axvline(x=15, color='orange', linestyle='--', label='QR-M limit (15%)')
        ax2.axvline(x=30, color='red', linestyle='--', label='QR-H limit (30%)')
        ax2.legend()
        ax2.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    @staticmethod
    def generate_html_report(results: Dict,
                            output_path: str = "watermark_report.html"):
        """
        Generate comprehensive HTML report.

        results format:
        {
            'summary': {...},
            'tests': [...],
            'images': {...}
        }
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Watermark Analysis Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
            border-left: 4px solid #4CAF50;
            padding-left: 10px;
        }}
        .summary-box {{
            background: white;
            border-radius: 8px;
            padding: 20px;
            margin: 20px 0;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metric {{
            display: inline-block;
            margin: 10px 20px 10px 0;
            padding: 10px;
            background: #f9f9f9;
            border-radius: 4px;
        }}
        .metric-label {{
            font-weight: bold;
            color: #666;
        }}
        .metric-value {{
            font-size: 24px;
            color: #4CAF50;
            font-weight: bold;
        }}
        .success {{
            color: #4CAF50;
        }}
        .failure {{
            color: #f44336;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            margin: 20px 0;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            color: #666;
            font-size: 14px;
        }}
        img {{
            max-width: 100%;
            border-radius: 4px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
    </style>
</head>
<body>
    <h1>🔒 Watermark Analysis Report</h1>
    <p><strong>Generated:</strong> {timestamp}</p>

    <div class="summary-box">
        <h2>Executive Summary</h2>
        <div class="metric">
            <div class="metric-label">PSNR</div>
            <div class="metric-value">{results.get('summary', {}).get('psnr', 0):.2f} dB</div>
        </div>
        <div class="metric">
            <div class="metric-label">SSIM</div>
            <div class="metric-value">{results.get('summary', {}).get('ssim', 0):.4f}</div>
        </div>
        <div class="metric">
            <div class="metric-label">BER (No Attack)</div>
            <div class="metric-value">{results.get('summary', {}).get('ber', 0)*100:.2f}%</div>
        </div>
        <div class="metric">
            <div class="metric-label">Tests Passed</div>
            <div class="metric-value">{results.get('summary', {}).get('tests_passed', 0)}/{results.get('summary', {}).get('tests_total', 0)}</div>
        </div>
    </div>

    <h2>📊 Test Results</h2>
    <table>
        <thead>
            <tr>
                <th>Test Name</th>
                <th>Status</th>
                <th>BER</th>
                <th>QR Decoded</th>
                <th>Notes</th>
            </tr>
        </thead>
        <tbody>
"""

        # Add test results rows
        for test in results.get('tests', []):
            status_class = 'success' if test.get('passed') else 'failure'
            status_text = '✅ PASS' if test.get('passed') else '❌ FAIL'
            ber_text = f"{test.get('ber', 0)*100:.2f}%"
            qr_status = '✅' if test.get('qr_decoded') else '❌'

            html_content += f"""
            <tr>
                <td>{test.get('name', 'Unknown')}</td>
                <td class="{status_class}">{status_text}</td>
                <td>{ber_text}</td>
                <td>{qr_status}</td>
                <td>{test.get('notes', '-')}</td>
            </tr>
"""

        html_content += """
        </tbody>
    </table>

    <h2>🖼️ Visual Comparison</h2>
"""

        # Add images if provided
        for img_name, img_path in results.get('images', {}).items():
            html_content += f"""
    <h3>{img_name}</h3>
    <img src="{img_path}" alt="{img_name}">
"""

        html_content += f"""
    <div class="footer">
        <p><strong>System Parameters:</strong></p>
        <ul>
            <li>DWT: {results.get('parameters', {}).get('wavelet', 'haar')} wavelet, level {results.get('parameters', {}).get('dwt_level', 2)}</li>
            <li>DCT: {results.get('parameters', {}).get('block_size', 8)}×{results.get('parameters', {}).get('block_size', 8)} blocks</li>
            <li>Embedding: Q={results.get('parameters', {}).get('Q', 30)}, α={results.get('parameters', {}).get('alpha', 0.4)}</li>
            <li>QR Error Correction: {results.get('parameters', {}).get('qr_ec', 'H')}</li>
        </ul>

        <p><em>Generated by DWT-DCT-SIFT Watermarking System</em></p>
    </div>
</body>
</html>
"""

        # Write HTML file
        with open(output_path, 'w') as f:
            f.write(html_content)

        return output_path


if __name__ == "__main__":
    print("Testing Visualizer...")

    # Create test data
    original = np.random.randint(100, 200, (512, 512, 3)).astype(np.uint8)
    watermarked = original + np.random.randint(-2, 3, original.shape).astype(np.uint8)
    watermarked = np.clip(watermarked, 0, 255)
    attacked = watermarked  # No attack for test
    qr_code = np.random.randint(0, 2, (100, 100)) * 255

    metrics = {
        'psnr': 45.5,
        'ssim': 0.98,
        'ber': 0.02,
        'qr_decoded': True,
        'decoded_data': 'Test-2024'
    }

    # Test comparison grid
    visualizer = WatermarkVisualizer()
    output1 = visualizer.create_comparison_grid(
        original, watermarked, attacked, qr_code, metrics,
        attack_name="JPEG Q=75",
        output_path="data/output/viz_comparison.png"
    )
    print(f"✅ Comparison grid saved: {output1}")

    # Test difference map
    output2 = visualizer.show_difference_map(
        original, watermarked,
        output_path="data/output/viz_difference.png"
    )
    print(f"✅ Difference map saved: {output2}")

    # Test robustness heatmap
    test_results = {
        'JPEG Q=95': {'success': True, 'ber': 0.03},
        'JPEG Q=75': {'success': False, 'ber': 0.08},
        'JPEG Q=60': {'success': False, 'ber': 0.12},
        'Resize 50%': {'success': True, 'ber': 0.01},
        'Rotation 5°': {'success': True, 'ber': 0.02},
    }
    output3 = visualizer.plot_robustness_heatmap(
        test_results,
        output_path="data/output/viz_robustness.png"
    )
    print(f"✅ Robustness heatmap saved: {output3}")

    # Test HTML report
    report_data = {
        'summary': {
            'psnr': 45.5,
            'ssim': 0.98,
            'ber': 0.02,
            'tests_passed': 8,
            'tests_total': 10
        },
        'tests': [
            {'name': 'No Attack', 'passed': True, 'ber': 0.02, 'qr_decoded': True, 'notes': 'Perfect extraction'},
            {'name': 'JPEG Q=75', 'passed': False, 'ber': 0.08, 'qr_decoded': False, 'notes': 'BER too high'},
        ],
        'images': {
            'Comparison Grid': output1,
            'Difference Map': output2,
            'Robustness Analysis': output3
        },
        'parameters': {
            'wavelet': 'haar',
            'dwt_level': 2,
            'block_size': 8,
            'Q': 50,
            'alpha': 0.4,
            'qr_ec': 'H'
        }
    }
    output4 = visualizer.generate_html_report(
        report_data,
        output_path="data/output/watermark_report.html"
    )
    print(f"✅ HTML report saved: {output4}")

    print("\n✅ Visualizer module working!")

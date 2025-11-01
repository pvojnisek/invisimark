# InvisiMark

> **Robust Invisible QR Code Watermarking for Images**

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Platform](https://img.shields.io/badge/platform-linux%20%7C%20macOS%20%7C%20windows-lightgrey.svg)

InvisiMark is a production-ready invisible watermarking system that embeds QR codes into images using a hybrid **DWT-DCT-SIFT** approach. The watermarks are imperceptible to the human eye yet survive aggressive compression and manipulation, including **Instagram and Facebook** processing pipelines.

## 🎯 Key Features

- **✨ Invisible Watermarks** - PSNR >40 dB, SSIM >0.95 (virtually imperceptible)
- **🛡️ Social Media Resistant** - Survives Instagram/Facebook compression
- **🔧 SIFT Alignment** - Handles rotation and geometric transformations
- **📱 QR Code Based** - Embed custom data (owner info, URLs, metadata)
- **⚡ Fast Processing** - <10 seconds extraction for 12MP images
- **🎨 12MP Support** - Optimized for high-resolution images (4080×3072)

## 📸 Visual Demo

### Before and After Watermarking

![Before/After Comparison](docs/images/demo_before_after.png)

*Left: Original image | Right: Watermarked (PSNR=44.8 dB, SSIM=0.992)*

### Attack Resilience

![Attack Resilience](docs/images/demo_attack_resilience.png)

*Watermark survives Instagram compression, Facebook processing, and resize attacks*

### QR Code Extraction

![QR Extraction](docs/images/demo_qr_extraction.png)

*QR code remains invisible but extractable even after Instagram processing*

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/pvojnisek/invisimark.git
cd invisimark

# Setup environment (using uv)
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Basic Usage

```python
from src.qr_handler import QRHandler
from src.dwt_dct_watermarker import DWTDCTWatermarker

# Initialize
qr_handler = QRHandler()
watermarker = DWTDCTWatermarker()

# Generate QR code
qr_code = qr_handler.generate_qr("Owner: John Doe | Copyright 2025", box_size=3)

# Embed watermark
watermarked_image, metadata = watermarker.embed(original_image, qr_code)
# PSNR: 44.84 dB, SSIM: 0.9922

# Extract watermark
extracted_qr = watermarker.extract(watermarked_image, metadata)
decoded_data = qr_handler.decode_qr(extracted_qr)
```

### Command Line Interface

```bash
# Embed watermark into a single image
uv run watermark_cli.py embed \
  -i photo.jpg \
  -o watermarked.jpg \
  -m "Copyright © 2025 John Doe"

# Batch watermark multiple images
uv run watermark_cli.py batch \
  -i input_images/ \
  -o watermarked/ \
  -m "John Doe"

# Extract watermark
uv run watermark_cli.py extract \
  -i watermarked.jpg

# Extract with original image for SIFT alignment
uv run watermark_cli.py extract \
  -i watermarked_attacked.jpg \
  --original original.jpg \
  --metadata watermarked.json

# Run robustness tests
uv run watermark_cli.py test \
  --original original.jpg \
  --watermarked watermarked.jpg \
  --report report.html

# Quick test (skip compression/rotation)
uv run watermark_cli.py test \
  --original original.jpg \
  --watermarked watermarked.jpg \
  --quick
```

## 📊 Performance

| Metric | Value | Description |
|--------|-------|-------------|
| **PSNR** | 40-45 dB | Imperceptibility (higher = better) |
| **SSIM** | 0.95-0.99 | Structural similarity (1 = identical) |
| **Extraction Time** | <10s | For 12MP images |
| **JPEG Q=75** | ✅ 100% | Instagram-level compression |
| **JPEG Q=70** | ✅ 100% | Facebook-level compression |
| **Resize 50%** | ✅ Pass | With upscaling |
| **Rotation ±15°** | ✅ Pass | With SIFT alignment |

## ⚙️ How It Works

InvisiMark uses a hybrid multi-domain approach:

1. **DWT (Discrete Wavelet Transform)** - Decomposes image into frequency bands
2. **DCT (Discrete Cosine Transform)** - Embeds watermark in mid-frequency coefficients
3. **SIFT (Scale-Invariant Feature Transform)** - Corrects geometric distortions

This combination provides:
- **Imperceptibility** - Changes in low-perceptibility frequency regions
- **Robustness** - Mid-frequency coefficients survive JPEG compression
- **Alignment** - SIFT handles rotation, scaling, and cropping

## ⚠️ QR Code Size Limitations

**Maximum Supported QR Code Size: 191×191 pixels**

The current configuration supports QR codes up to **191×191 pixels (36,481 bits)** for 12MP images (4080×3072).

### Capacity Calculation
- **Image resolution**: 4080×3072 pixels
- **After 2-level DWT**: LL2 band = 768×1020
- **DCT blocks**: 12,192 blocks (8×8 each)
- **Bits per block**: 3 (mid-frequency coefficients)
- **Total capacity**: 36,576 bits
- **Maximum QR**: 191×191 pixels

### Guidelines for QR Code Generation
```python
from src.qr_handler import QRHandler

qr_handler = QRHandler()

# Generate QR that fits within capacity
qr_code = qr_handler.generate_qr(
    "Owner: John Doe | Date: 2025",
    box_size=3,    # Smaller box_size = smaller QR
    version=1      # Lower version = smaller QR
)
```

**Note**: Larger QR codes require increased watermark capacity. See `docs/technical_specification.md` for capacity expansion options.

## 📚 Examples

Check out the `examples/` directory for complete working demonstrations:

- **[basic_usage.py](examples/basic_usage.py)** - Simple embed/extract workflow
- **[social_media_demo.py](examples/social_media_demo.py)** - Instagram/Facebook resilience test
- **[attack_resilience_demo.py](examples/attack_resilience_demo.py)** - Comprehensive attack testing

## 🔬 Technical Details

### Algorithm Overview

```
Input Image (RGB) → YCbCr conversion → Y channel
                         ↓
               2-level DWT (Haar wavelet)
                         ↓
                  LL2 sub-band extraction
                         ↓
               8×8 DCT block processing
                         ↓
      Mid-frequency coefficient embedding
                         ↓
            Inverse DCT → Inverse DWT
                         ↓
          YCbCr → RGB → Watermarked Image
```

### Configuration

Edit `config/watermark_config.yaml` to adjust:

```yaml
dwt:
  wavelet: 'haar'  # Wavelet type
  level: 2         # Decomposition level

embedding:
  alpha: 0.4       # Embedding strength (higher = more robust, less invisible)
  beta: 0.05       # Detail band strength

sift:
  min_match_count: 10      # Minimum keypoint matches
  ratio_threshold: 0.7     # Lowe's ratio test
  ransac_threshold: 5.0    # RANSAC threshold
```

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test suite
pytest tests/test_basic.py -v
pytest tests/test_robustness.py -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

## 📁 Project Structure

```
invisimark/
├── src/                           # Core implementation
│   ├── qr_handler.py              # QR code generation/decoding
│   ├── dwt_dct_watermarker.py     # Main watermarking algorithm
│   ├── sift_aligner.py            # SIFT-based alignment
│   ├── attacks.py                 # Attack simulation
│   ├── metrics.py                 # Quality metrics (PSNR/SSIM/BER)
│   └── visualizer.py              # Visualization tools
├── tests/                         # Test suite
│   ├── test_basic.py              # Basic functionality tests
│   └── test_robustness.py         # Robustness tests
├── examples/                      # Usage examples
│   ├── basic_usage.py
│   ├── social_media_demo.py
│   └── attack_resilience_demo.py
├── config/                        # Configuration
│   └── watermark_config.yaml
├── docs/                          # Documentation
│   ├── technical_specification.md
│   ├── implementation_plan.md
│   └── images/                    # Demo images
├── data/                          # Data directories
│   ├── input_images/
│   ├── output/
│   └── watermarked/
├── watermark_cli.py               # Command-line interface
├── README.md                      # This file
├── requirements.txt               # Dependencies
└── LICENSE                        # MIT License
```

## 📖 Documentation

- **[Technical Specification](docs/technical_specification.md)** - Detailed algorithm description
- **[Implementation Plan](docs/implementation_plan.md)** - Development roadmap
- **[API Reference](docs/)** - Complete API documentation

## 🛠️ Requirements

- Python 3.8+
- OpenCV with SIFT support
- PyWavelets
- NumPy, SciPy
- scikit-image
- qrcode, pyzbar

See `requirements.txt` for complete list.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

### Core Research Papers

**Primary Algorithm Foundation:**
- **Chow, Y., Susilo, W., Tonien, J., Zong, W. (2017)** - ["A QR Code Watermarking Approach Based on the DWT-DCT Technique"](https://link.springer.com/chapter/10.1007/978-3-319-60055-0_5) - ACISP 2017
  - *Contribution*: Core DWT-DCT hybrid approach for QR codes with error correction

- ["A Hybrid Robust Image Watermarking Method Based on DWT-DCT and SIFT for Copyright Protection"](https://www.mdpi.com/2076-3417/11/22/10816) (2021) - MDPI Applied Sciences
  - *Contribution*: SIFT integration for geometric attack resistance (rotation, scaling)

**Supporting Research:**
- ["Digital watermarking with improved SMS applied for QR code"](https://www.sciencedirect.com/science/article/pii/S1568494619307240) (2020) - Applied Soft Computing - DWT-SVD optimization
- ["Robust and Secured Image Watermarking using DWT and Encryption with QR Codes"](https://ieeexplore.ieee.org/document/7023259) (2014) - IEEE
- ["Image Robust Watermarking Method Based on DWT-SVD Transform and Chaotic Map"](https://www.mdpi.com/2079-9292/13/7/1355) (Wu, 2024) - MDPI Electronics
- ["Resampling-Detection-Network-Based Robust Image Watermarking against Scaling and Cutting"](https://www.mdpi.com/1424-8220/23/14/6324) (2023) - MDPI Sensors

### Python Libraries

**Evaluated for Implementation:**
1. [**blind-watermark**](https://github.com/guofei9987/blind_watermark) (guofei9987) - DWT-DCT-SVD implementation
   - Selected as best available package
   - 6,136 GitHub stars

2. [**invisible-watermark**](https://github.com/ShieldMnt/invisible-watermark) (ShieldMnt/Stability AI) - DWT-DCT variants
   - Rejected: Not robust to resize attacks

3. [**invisible-qr-watermark**](https://github.com/SerhiiStets/invisible-qr-watermark) (SerhiiStets) - QR-specific watermarking
   - Evaluated but too basic

**Dependencies Used:**
- [OpenCV](https://github.com/opencv/opencv-python) (SIFT, DCT operations)
- [PyWavelets](https://github.com/PyWavelets/pywt) (DWT implementation)
- [python-qrcode](https://github.com/lincolnloop/python-qrcode) (QR generation)
- [pyzbar](https://github.com/NaturalHistoryMuseum/pyzbar) (QR decoding)
- [scikit-image](https://github.com/scikit-image/scikit-image) (PSNR/SSIM metrics)

### GitHub Projects Referenced

**Implementation Examples:**
- [diptamath/Invisible-Image-watermarking](https://github.com/diptamath/Invisible-Image-watermarking) - LSB QR watermarking approach
- [diptamath/DWT-DCT-Digital-Image-Watermarking](https://github.com/diptamath/DWT-DCT-Digital-Image-Watermarking) - Hybrid algorithm examples
- [hieunguyen1053/digital-watermarking](https://github.com/hieunguyen1053/digital-watermarking) - DCT/DWT comparison
- [CheriWen/Pic_Embedded_QR](https://github.com/CheriWen/Pic_Embedded_QR) - OpenCV-based QR steganography

**Advanced Reference:**
- [facebookresearch/ssl_watermarking](https://github.com/facebookresearch/ssl_watermarking) - Deep learning approach (evaluated but not used)

### Key Technical Concepts

**From Research:**
- Mid-frequency DCT coefficient embedding (positions 15-25 in zig-zag)
- SIFT keypoint matching with RANSAC for geometric correction
- QR code error correction levels (30% with 'H' level)
- Multi-level DWT decomposition (LL sub-band selection)
- Instagram/Facebook compression pipelines (JPEG Q=75/70)

**Attack Resistance Strategies:**
- DWT for resize resistance (from multiple papers)
- DCT for JPEG compression resistance
- SIFT for rotation/scaling correction
- QR error correction as final layer

### Configuration Sources

**Parameter Selection Based On:**
- Academic benchmarks: PSNR > 40 dB, SSIM > 0.95
- Social media specs: Instagram (1080x1350, Q=75), Facebook (720px, Q=70)
- DWT wavelets comparison studies (Haar selected for JPEG robustness)
- SIFT matching thresholds from OpenCV documentation

### Testing Methodology

**Inspired By:**
- ["WAVES: Benchmarking the Robustness of Image Watermarks"](https://arxiv.org/abs/2401.08573) (2024) - arXiv
- Attack taxonomies from multiple watermarking surveys
- Social media processing pipelines from industry analysis

## 📧 Contact

Project Link: [https://github.com/pvojnisek/invisimark](https://github.com/pvojnisek/invisimark)

---

**⭐ If you find InvisiMark useful, please consider giving it a star!**

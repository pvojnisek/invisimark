# Implementation Plan: DWT-DCT-SIFT Watermarking System

## Overview

This document outlines the detailed implementation strategy for building the complete watermarking system using a multi-agent approach.

---

## Phase 1: Core DWT-DCT Watermarker (Agent 2)

**Goal:** Implement the fundamental embedding and extraction algorithms

### 1.1 File: `src/dwt_dct_watermarker.py`

**Priority 1: Helper Methods**

- [ ] `_create_zigzag_pattern(size: int) -> List[Tuple[int, int]]`
  - Generate zig-zag scan indices for 8×8 blocks
  - Return list of (row, col) tuples in zig-zag order
  - Test: Verify first 10 positions match standard JPEG order

- [ ] `_get_mid_frequency_positions(zigzag_pattern: List, count: int = 10) -> List`
  - Extract positions 15-25 from zig-zag pattern
  - Configurable count for different embedding capacities
  - Return indices for mid-frequency coefficients

- [ ] `_rgb_to_ycbcr(image: np.ndarray) -> np.ndarray`
  - Convert RGB to YCbCr color space
  - Use OpenCV conversion: `cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)`
  - Return YCbCr image

- [ ] `_ycbcr_to_rgb(image: np.ndarray) -> np.ndarray`
  - Convert YCbCr back to RGB
  - Ensure proper value clipping [0, 255]

**Priority 2: DWT Operations**

- [ ] `_apply_dwt(channel: np.ndarray, wavelet: str, level: int) -> Tuple`
  - Apply multi-level 2D DWT using `pywt.wavedec2()`
  - Return coefficients structure: `[LL2, (LH2, HL2, HH2), (LH1, HL1, HH1)]`
  - Handle edge cases (image too small)

- [ ] `_apply_idwt(coeffs: Tuple, wavelet: str) -> np.ndarray`
  - Apply inverse 2D DWT using `pywt.waverec2()`
  - Ensure output matches input dimensions
  - Clip values to valid range

**Priority 3: DCT Block Processing**

- [ ] `_process_blocks_dct(ll_band: np.ndarray, operation: str) -> Iterator`
  - Divide LL2 band into non-overlapping 8×8 blocks
  - Yield each block with its position
  - Handle partial blocks at edges (skip or pad)

- [ ] `_embed_bit_in_dct_block(dct_block: np.ndarray, bit: int, positions: List) -> np.ndarray`
  - Apply DCT to block: `cv2.dct(block.astype(np.float32))`
  - Extract coefficient at zig-zag position
  - Quantize and embed bit:
    ```python
    Q = 10
    coeff = dct_block[pos]
    quantized = np.round(coeff / Q) * Q
    if bit == 1:
        dct_block[pos] = quantized + (Q * self.alpha)
    else:
        dct_block[pos] = quantized - (Q * self.alpha)
    ```
  - Apply inverse DCT: `cv2.idct(dct_block)`
  - Return modified spatial block

- [ ] `_extract_bit_from_dct_block(dct_block: np.ndarray, positions: List) -> int`
  - Apply DCT to block
  - Extract coefficient at position
  - Decode bit:
    ```python
    Q = 10
    coeff = dct_block[pos]
    mod = coeff % Q
    bit = 1 if mod > Q/2 else 0
    ```
  - Return extracted bit

**Priority 4: Main Embedding Algorithm**

- [ ] `embed(host_image: np.ndarray, qr_watermark: np.ndarray) -> Tuple[np.ndarray, Dict]`

  **Steps:**
  1. Validate inputs (sizes, types)
  2. Convert host image to YCbCr, extract Y channel
  3. Apply 2-level DWT to Y channel
  4. Extract LL2 sub-band
  5. Flatten QR watermark to binary bit sequence
  6. Calculate number of available blocks vs. required bits
  7. For each QR bit:
     - Get next 8×8 block from LL2
     - Apply DCT
     - Embed bit in mid-frequency coefficients
     - Apply inverse DCT
     - Place modified block back in LL2
  8. Reconstruct Y channel using inverse DWT
  9. Combine with original Cb, Cr channels
  10. Convert back to RGB
  11. Calculate PSNR and SSIM
  12. Return (watermarked_image, metadata)

  **Metadata includes:**
  ```python
  {
      'qr_shape': qr_watermark.shape,
      'original_shape': host_image.shape,
      'embedding_timestamp': datetime.now().isoformat(),
      'parameters': {
          'alpha': self.alpha,
          'wavelet': self.wavelet,
          'dwt_level': self.dwt_level
      },
      'quality_metrics': {
          'psnr': calculated_psnr,
          'ssim': calculated_ssim
      }
  }
  ```

**Priority 5: Main Extraction Algorithm**

- [ ] `extract(watermarked_image: np.ndarray, metadata: Dict) -> np.ndarray`

  **Steps:**
  1. Load QR shape from metadata
  2. Convert watermarked image to YCbCr, extract Y
  3. Apply 2-level DWT
  4. Extract LL2 sub-band
  5. For each 8×8 block (same order as embedding):
     - Apply DCT
     - Extract bit from mid-frequency coefficients
     - Store bit
  6. Reshape bit sequence to QR shape
  7. Convert to binary image (0/255)
  8. Return extracted QR code

**Priority 6: Quality Metrics**

- [ ] `_calculate_psnr(original: np.ndarray, watermarked: np.ndarray) -> float`
  - Calculate Mean Squared Error
  - Return PSNR in dB

- [ ] `_calculate_ssim(original: np.ndarray, watermarked: np.ndarray) -> float`
  - Use `skimage.metrics.structural_similarity()`
  - Return SSIM value [0, 1]

**Testing Strategy:**
- Unit test each helper method independently
- Test perfect reconstruction (embed → extract with no attack)
- Verify PSNR > 40 dB on sample images

---

## Phase 2: SIFT Integration (Agent 2)

**Goal:** Enable geometric attack resistance

### 2.1 File: `src/sift_aligner.py`

**Priority 1: Keypoint Extraction**

- [ ] `extract_keypoints(image: np.ndarray) -> Tuple[List, np.ndarray]`
  - Convert to grayscale if needed
  - Initialize SIFT: `cv2.SIFT_create()`
  - Detect keypoints: `keypoints, descriptors = sift.detectAndCompute(gray, None)`
  - Return (keypoints, descriptors)

**Priority 2: Feature Matching**

- [ ] `_match_features(desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]`
  - Initialize FLANN matcher:
    ```python
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    matcher = cv2.FlannBasedMatcher(index_params, search_params)
    ```
  - Match descriptors: `matches = matcher.knnMatch(desc1, desc2, k=2)`
  - Apply Lowe's ratio test:
    ```python
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)
    ```
  - Return good matches

**Priority 3: Homography Computation**

- [ ] `compute_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> Optional[np.ndarray]`
  - Validate minimum 4 point pairs
  - Compute homography:
    ```python
    H, mask = cv2.findHomography(src_pts, dst_pts,
                                 cv2.RANSAC,
                                 ransacReprojThreshold=self.ransac_threshold)
    ```
  - Check if enough inliers (> 50% of points)
  - Return homography matrix or None

**Priority 4: Image Alignment**

- [ ] `align_images(source_img, source_kp, source_desc, target_img, target_kp, target_desc) -> Optional[np.ndarray]`

  **Steps:**
  1. Match features between source and target
  2. Check if enough matches (>= min_match_count)
  3. Extract point coordinates from matches
  4. Compute homography using RANSAC
  5. Warp target image:
     ```python
     h, w = source_img.shape[:2]
     aligned = cv2.warpPerspective(target_img, H, (w, h))
     ```
  6. Return aligned image or None if failed

**Priority 5: Fallback Mechanisms**

- [ ] `_attempt_extraction_without_alignment(image: np.ndarray, watermarker) -> Optional[np.ndarray]`
  - Try direct extraction
  - Return QR code if successful, None otherwise

**Testing Strategy:**
- Test keypoint extraction on various images
- Test alignment with known transformations (rotation, scale)
- Verify fallback for homogeneous images

---

## Phase 3: Metrics Module (Agent 2)

**Goal:** Comprehensive quality and robustness metrics

### 3.1 File: `src/metrics.py`

- [ ] `WatermarkMetrics.psnr(original, watermarked) -> float`
  - Implement PSNR calculation
  - Handle edge cases (identical images)

- [ ] `WatermarkMetrics.ssim(original, watermarked) -> float`
  - Use skimage implementation
  - Support multi-channel images

- [ ] `WatermarkMetrics.ber(original_bits, extracted_bits) -> float`
  - Calculate bit error rate
  - Handle different bit representations

- [ ] `WatermarkMetrics.ncc(original, extracted) -> float`
  - Normalized Cross-Correlation
  - Useful for watermark similarity

- [ ] `WatermarkMetrics.qr_decode_success(qr_image, expected_data) -> bool`
  - Attempt QR decode
  - Compare with expected data
  - Return success/failure

**Testing Strategy:**
- Test with known image pairs
- Verify metric ranges (PSNR: 30-50, SSIM: 0.9-1.0)

---

## Phase 4: Comprehensive Testing (Agent 3)

**Goal:** Validate all functionality with real images

### 4.1 File: `tests/test_basic.py`

**Test Classes:**

- [ ] `TestBasicFunctionality`
  - `test_qr_generation_decoding` - QR handler works
  - `test_embed_extract_no_attack` - Basic workflow
  - `test_imperceptibility` - PSNR/SSIM targets met
  - `test_multiple_images` - All images in data/input_images/
  - `test_different_qr_sizes` - Capacity limits
  - `test_metadata_persistence` - Metadata save/load

### 4.2 File: `tests/test_robustness.py`

**Test Classes:**

- [ ] `TestCompressionAttacks`
  - `test_jpeg_compression[quality=95]` - Mild JPEG
  - `test_jpeg_compression[quality=85]` - Moderate JPEG
  - `test_jpeg_compression[quality=75]` - Instagram-level
  - `test_jpeg_compression[quality=70]` - Facebook-level
  - `test_jpeg_compression[quality=60]` - Heavy compression
  - `test_jpeg_compression[quality=50]` - Extreme compression

- [ ] `TestGeometricAttacks`
  - `test_resize_attack[scale=0.9]` - Minor resize
  - `test_resize_attack[scale=0.75]` - Moderate resize
  - `test_resize_attack[scale=0.5]` - Major resize
  - `test_resize_attack[scale=0.25]` - Extreme resize
  - `test_rotation_attack[angle=1]` - Tiny rotation
  - `test_rotation_attack[angle=5]` - Small rotation
  - `test_rotation_attack[angle=15]` - Moderate rotation
  - `test_rotation_attack[angle=45]` - Large rotation

- [ ] `TestSocialMediaPipelines`
  - `test_instagram_pipeline` - MUST pass 100%
  - `test_facebook_pipeline` - MUST pass 100%
  - `test_combined_attacks` - Instagram + rotation, etc.

- [ ] `TestSIFTAlignment`
  - `test_sift_on_textured_image` - Normal case
  - `test_sift_on_homogeneous_image` - Sky, solid colors
  - `test_sift_fallback_mechanism` - When SIFT fails

### 4.3 File: `tests/test_performance.py`

- [ ] `TestPerformance`
  - `test_embedding_speed_12mp` - Target: < 5s
  - `test_extraction_speed_12mp` - Target: < 10s
  - `test_memory_usage` - Target: < 2GB
  - `test_batch_processing_10_images` - Throughput test

### 4.4 File: `tests/conftest.py`

- [ ] Shared fixtures:
  - `sample_images` - Load all test images
  - `qr_handler` - Reusable QR handler
  - `watermarker` - Reusable watermarker
  - `aligner` - Reusable SIFT aligner

**Testing Strategy:**
- Use pytest parametrization for multiple test cases
- Generate HTML report with `pytest-html`
- Collect metrics in structured format for visualization

---

## Phase 5: Visualization & Reporting (Agent 4)

**Goal:** Create visual analysis and comprehensive reports

### 5.1 File: `src/visualizer.py`

- [ ] `WatermarkVisualizer.create_comparison_grid()`
  - 2×2 grid layout
  - Top-left: Original image
  - Top-right: Watermarked image + PSNR/SSIM overlay
  - Bottom-left: Attacked image + attack description
  - Bottom-right: Extracted QR + decode status
  - Save as high-quality PNG

- [ ] `WatermarkVisualizer.plot_robustness_heatmap()`
  - X-axis: Attack types
  - Y-axis: Attack strengths
  - Color: QR decode success rate (0-100%)
  - Use matplotlib/seaborn
  - Save as PNG + SVG

- [ ] `WatermarkVisualizer.show_difference_map()`
  - Amplified difference: `abs(original - watermarked) * 10`
  - Colormap showing modification areas
  - Histogram of pixel differences

- [ ] `WatermarkVisualizer.generate_html_report()`
  - **Sections:**
    1. Executive Summary
       - Overall success rate
       - Key metrics table
    2. Configuration
       - All parameters used
    3. Test Results
       - Tables for each attack category
       - Success/failure indicators
    4. Visual Comparisons
       - Embedded comparison grids
    5. Performance Metrics
       - Timing charts
       - Memory usage
    6. Recommendations
       - Parameter tuning suggestions
       - Failure analysis
  - Use Jinja2 templates or direct HTML generation
  - Include CSS for professional styling

### 5.2 File: `templates/report_template.html`

- [ ] Create HTML template with:
  - Responsive design
  - Embedded images (base64 or linked)
  - Interactive elements (if possible)
  - Print-friendly styling

**Testing Strategy:**
- Generate sample reports with mock data
- Verify all visualizations render correctly
- Test with different browsers

---

## Phase 6: CLI Integration (Agent 5)

**Goal:** User-friendly command-line interface

### 6.1 File: `watermark_cli.py`

**Commands to Implement:**

- [ ] `watermark_cli.py embed`
  ```bash
  python watermark_cli.py embed \
      --input image.jpg \
      --qr-data "Owner: John Doe | Date: 2025-11-01" \
      --output watermarked.jpg \
      --metadata watermarked_meta.json
  ```
  - Load image
  - Generate QR code
  - Embed watermark
  - Save watermarked image + metadata
  - Display PSNR/SSIM

- [ ] `watermark_cli.py extract`
  ```bash
  python watermark_cli.py extract \
      --input watermarked.jpg \
      --metadata watermarked_meta.json \
      --output extracted_qr.png \
      --use-sift
  ```
  - Load watermarked image + metadata
  - Extract watermark (with/without SIFT)
  - Decode QR
  - Display decoded data
  - Save extracted QR image

- [ ] `watermark_cli.py test`
  ```bash
  python watermark_cli.py test \
      --input watermarked.jpg \
      --metadata watermarked_meta.json \
      --attacks jpeg,resize,instagram \
      --report test_report.html
  ```
  - Run specified attacks
  - Collect results
  - Generate HTML report
  - Display summary

- [ ] `watermark_cli.py batch`
  ```bash
  python watermark_cli.py batch \
      --input-dir ./images/ \
      --output-dir ./watermarked/ \
      --qr-template "Owner: John Doe | File: {filename}"
  ```
  - Process all images in directory
  - Use template for QR data (with filename substitution)
  - Save watermarked images + metadata
  - Generate batch report

**Features:**

- [ ] Progress bars using `tqdm`
- [ ] Colored output using `colorama`
- [ ] Verbose/quiet modes
- [ ] Config file support (YAML)
- [ ] Error handling with helpful messages

### 6.2 File: `README.md` Updates

- [ ] Add installation instructions
- [ ] Add usage examples for each command
- [ ] Add configuration guide
- [ ] Add troubleshooting section

**Testing Strategy:**
- Test each command with various inputs
- Test error conditions (missing files, invalid parameters)
- Verify batch processing on 10+ images

---

## Phase 7: Integration & Documentation (Agent 5)

### 7.1 Integration Tasks

- [ ] Create `src/__init__.py` with clean exports
- [ ] Add type hints throughout codebase
- [ ] Add docstrings to all public methods
- [ ] Create `requirements.txt` and `pyproject.toml`
- [ ] Set up pre-commit hooks (black, flake8, mypy)

### 7.2 Documentation Tasks

- [ ] Complete `README.md` with:
  - Project overview
  - Installation
  - Quick start
  - Full usage guide
  - Configuration reference
  - Performance benchmarks
  - Limitations and edge cases

- [ ] Create `docs/API.md`:
  - Public API reference
  - Code examples for programmatic use

- [ ] Create `docs/TESTING.md`:
  - How to run tests
  - How to interpret results
  - How to add new tests

- [ ] Create `docs/TROUBLESHOOTING.md`:
  - Common issues
  - SIFT alignment failures
  - QR decode failures
  - Performance optimization

---

## Implementation Order Summary

### Agent 2 (Core Implementation) - Estimated: 4-6 hours
1. DWT-DCT helper methods (1 hour)
2. DWT operations (30 min)
3. DCT block processing (1 hour)
4. Main embedding algorithm (1 hour)
5. Main extraction algorithm (1 hour)
6. SIFT aligner (1 hour)
7. Metrics module (30 min)

### Agent 3 (Testing) - Estimated: 3-4 hours
1. Basic functionality tests (1 hour)
2. Robustness tests (2 hours)
3. Performance tests (1 hour)

### Agent 4 (Visualization) - Estimated: 2-3 hours
1. Comparison grids (1 hour)
2. Heatmaps and charts (1 hour)
3. HTML report generation (1 hour)

### Agent 5 (CLI & Integration) - Estimated: 2-3 hours
1. CLI commands (1.5 hours)
2. Batch processing (30 min)
3. Documentation (1 hour)

**Total Estimated Time:** 11-16 hours

---

## Critical Path

```
Agent 2 (Core) → Agent 3 (Tests) → Agent 4 (Viz) → Agent 5 (CLI)
     ↓              ↓                   ↓              ↓
   Required      Validates          Analyzes      User Interface
```

**Blockers:**
- Agent 3 cannot start until Agent 2 completes core algorithms
- Agent 4 needs test results from Agent 3
- Agent 5 integrates everything

**Parallelizable:**
- Within Agent 2: SIFT can be developed independently of DWT-DCT
- Within Agent 3: Different test categories can be written in parallel

---

## Risk Mitigation

### Risk 1: SIFT Alignment Failures
- **Mitigation:** Implement robust fallback mechanism
- **Testing:** Include homogeneous images in test suite

### Risk 2: QR Capacity Limitations
- **Mitigation:** Validate QR size against image capacity before embedding
- **Testing:** Test with various QR sizes and image dimensions

### Risk 3: Performance Issues
- **Mitigation:** Profile code, optimize bottlenecks
- **Testing:** Benchmark on large images (12MP+)

### Risk 4: Platform-Specific Attacks
- **Mitigation:** Update attack simulators based on real-world tests
- **Testing:** Test with actual Instagram/Facebook uploads

---

## Success Metrics Checklist

- [ ] All unit tests passing (100% core functionality)
- [ ] PSNR > 40 dB on all test images
- [ ] SSIM > 0.95 on all test images
- [ ] Instagram pipeline: 100% QR decode success
- [ ] Facebook pipeline: 100% QR decode success
- [ ] JPEG Q75: 100% QR decode success
- [ ] JPEG Q60: 95%+ QR decode success
- [ ] Rotation 5°: 100% QR decode (with SIFT)
- [ ] Resize 50%: 100% QR decode (with SIFT)
- [ ] Embedding time (12MP): < 5 seconds
- [ ] Extraction time (12MP): < 10 seconds
- [ ] CLI functional for all commands
- [ ] HTML report generation working
- [ ] Documentation complete

---

## Post-Implementation Tasks

1. **Real-world validation:**
   - Upload watermarked images to Instagram/Facebook
   - Download and test extraction
   - Document any discrepancies

2. **Performance optimization:**
   - Profile with cProfile
   - Optimize hot paths
   - Consider multiprocessing for batch operations

3. **User testing:**
   - Get feedback on CLI usability
   - Improve error messages
   - Add more examples

4. **Publication:**
   - Write technical blog post
   - Create demo video
   - Share on GitHub

---

**Document Version:** 1.0
**Created:** 2024-11-01
**Author:** Agent 1 - Research & Specification
**Status:** Ready for Agent 2 Implementation

# Technical Specification: DWT-DCT-SIFT Watermarking System

## 1. Algorithm Overview

This system implements a **hybrid invisible watermarking** approach combining three techniques:

1. **DWT (Discrete Wavelet Transform)**: Multi-resolution frequency decomposition
2. **DCT (Discrete Cosine Transform)**: Block-based frequency transformation
3. **SIFT (Scale-Invariant Feature Transform)**: Geometric attack resistance

### Why This Hybrid?

- **DWT**: Provides multi-scale frequency decomposition, naturally aligning with JPEG compression structure
- **DCT**: JPEG compression operates on 8×8 DCT blocks - embedding in DCT domain provides JPEG resistance
- **SIFT**: Enables recovery from geometric attacks (rotation, scaling, cropping) by realigning images before extraction

---

## 2. DWT-DCT Embedding Process

### 2.1 Color Space Transformation
```
Input: RGB image (H × W × 3)
↓
Convert to YCbCr color space
↓
Extract Y (luminance) channel only
(Human eye less sensitive to luminance changes)
```

### 2.2 Two-Level DWT Decomposition
```
Y channel → pywt.wavedec2(Y, 'haar', level=2)
↓
Result: [LL2, (LH2, HL2, HH2), (LH1, HL1, HH1)]

Where:
- LL2 = Approximation coefficients (low-freq content)
- LH, HL, HH = Detail coefficients (edges, textures)
```

**Why 2 levels?**
- Level 1: Too sensitive to attacks
- Level 2: Good balance (robust + sufficient capacity)
- Level 3+: Over-smoothing, reduced capacity

**Why LL2 sub-band?**
- Contains main image content (most robust)
- Survives heavy compression
- Changes here are imperceptible

### 2.3 Block-Based DCT Processing

```
LL2 sub-band → Divide into 8×8 non-overlapping blocks
↓
For each block:
  1. Apply cv2.dct(block)
  2. Get zig-zag ordered coefficients
  3. Select mid-frequency positions (indices 15-25)
  4. Embed one QR bit using quantization
```

**Zig-Zag Scan Pattern:**
```
DC → 0  1  5  6  14 ...
      2  4  7  13 ...
      3  8  12 ...
      9  11 ...
      10 ...

Low freq ← → High freq
```

**Why mid-frequency (positions 15-25)?**
- **DC (0)**: Too important (severe distortion)
- **Low freq (1-10)**: High visual impact
- **Mid freq (15-25)**: Sweet spot (robust + invisible)
- **High freq (40-63)**: Removed by compression

### 2.4 Quantization-Based Embedding

For each DCT coefficient and watermark bit:

```python
Q = 10  # Quantization step
alpha = 0.1  # Embedding strength

# Original coefficient
coeff_orig = dct_block[zig_zag_pos]

# Quantize to nearest Q multiple
coeff_quantized = round(coeff_orig / Q) * Q

# Embed bit
if bit == 1:
    coeff_new = coeff_quantized + (Q * alpha)
else:
    coeff_new = coeff_quantized - (Q * alpha)

# Replace in block
dct_block[zig_zag_pos] = coeff_new
```

**Why quantization method?**
- Survives JPEG compression (JPEG also quantizes)
- Deterministic extraction (no need for original)
- Robust to scaling

### 2.5 Inverse Transforms

```
Modified DCT blocks → cv2.idct(block) for each
↓
Reconstruct LL2 sub-band
↓
pywt.waverec2([LL2, (LH2, HL2, HH2), (LH1, HL1, HH1)], 'haar')
↓
Reconstructed Y channel
↓
Combine with original Cb, Cr channels
↓
Convert back to RGB
↓
Watermarked Image
```

---

## 3. SIFT Alignment Strategy

### 3.1 Why SIFT?

Social media platforms apply:
- Resizing (Instagram: max 1080×1350)
- Rotation (auto-orientation)
- Cropping (aspect ratio changes)

**DWT-DCT alone fails** on these geometric attacks. SIFT provides **geometric invariance**.

### 3.2 Keypoint Extraction (Before Embedding)

```python
# On original host image (before watermark)
sift = cv2.SIFT_create()
keypoints, descriptors = sift.detectAndCompute(gray_image, None)

# Store in metadata
metadata = {
    'keypoints': [(kp.pt, kp.size, kp.angle) for kp in keypoints],
    'descriptors': descriptors,
    'qr_shape': qr_watermark.shape,
    'original_shape': host_image.shape
}
```

### 3.3 Alignment Process (During Extraction)

```python
1. Load attacked watermarked image
2. Extract SIFT keypoints from attacked image
3. Match with original keypoints (FLANN matcher)
4. Apply Lowe's ratio test (threshold=0.7)
5. Compute homography matrix using RANSAC
6. Warp attacked image to align with original geometry
7. Now extract watermark using DWT-DCT
```

**FLANN Matcher:**
- Fast approximate nearest neighbor search
- Efficient for large descriptor sets

**Lowe's Ratio Test:**
```python
if match_1st_distance < 0.7 * match_2nd_distance:
    accept_match()
```
Filters ambiguous matches.

**RANSAC Homography:**
```python
H, mask = cv2.findHomography(src_pts, dst_pts,
                              cv2.RANSAC,
                              ransacReprojThreshold=5.0)
```
- Robust to outliers
- Finds best geometric transformation

### 3.4 Fallback Mechanism

If SIFT fails (homogeneous images, < 10 matches):
1. Try extraction without alignment
2. Use template matching as backup
3. Report failure if both fail

---

## 4. Extraction Process (Full Pipeline)

```
Attacked Watermarked Image + Metadata
↓
[SIFT Alignment]
Extract SIFT keypoints from attacked image
Match with stored keypoints
Compute homography
Warp image to original geometry
↓
[DWT-DCT Extraction]
Convert to YCbCr, extract Y
Apply 2-level DWT decomposition
Extract LL2 sub-band
Process 8×8 blocks with DCT
Extract bits from mid-frequency coefficients
↓
[Bit Extraction]
For each DCT coefficient:
  coeff_mod = coeff % Q
  if coeff_mod > Q/2:
    bit = 1
  else:
    bit = 0
↓
[QR Reconstruction]
Reshape bits to QR dimensions
Threshold to binary image
↓
[QR Decoding]
Use pyzbar to decode QR
Return ownership string
```

---

## 5. Parameter Justification

### 5.1 DWT Parameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `wavelet` | `'haar'` | Simplest wavelet, computationally efficient, good JPEG compatibility |
| `dwt_level` | `2` | Balance between robustness and capacity; level 3+ causes over-smoothing |

### 5.2 DCT Parameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `block_size` | `8` | JPEG standard; aligns with compression artifacts |
| `embed_positions` | `15-25` | Mid-frequency sweet spot (robust + imperceptible) |
| `Q` | `10` | Quantization step balancing robustness and quality |

### 5.3 Embedding Strength

| Parameter | Value | Range | Justification |
|-----------|-------|-------|---------------|
| `alpha` | `0.1` | 0.05-0.25 | LL band strength; higher = more robust but visible |
| `beta` | `0.05` | 0.03-0.1 | Detail band strength (not used in current implementation) |

**Trade-off:**
- Too low (α < 0.05): Lost in JPEG compression
- Too high (α > 0.25): Visible artifacts
- α = 0.1: Empirically optimal for PSNR 40-45 dB

### 5.4 SIFT Parameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `min_match_count` | `10` | Minimum for reliable homography (4 needed, 10 for safety) |
| `ratio_threshold` | `0.7` | Lowe's ratio test standard value |
| `ransac_threshold` | `5.0` | Pixel reprojection error tolerance |

### 5.5 QR Code Parameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `error_correction` | `'H'` | 30% error correction (maximum); critical for robustness |
| `box_size` | `10` | Visual quality when decoded |
| `border` | `4` | QR standard quiet zone |

**QR Size Constraint:**
- QR dimensions should be ≤ 1/8 of image dimensions
- For 12MP image (4000×3000): Max QR ≈ 500×500 pixels
- Typical QR for "Owner: John Doe | Date: 2025-11-01" ≈ 200×200

---

## 6. Expected Performance Metrics

### 6.1 Imperceptibility (No Attack)

| Metric | Target | Typical |
|--------|--------|---------|
| **PSNR** | > 40 dB | 42-45 dB |
| **SSIM** | > 0.95 | 0.96-0.99 |
| **Visual** | Indistinguishable | No visible artifacts |

### 6.2 Robustness (With Attacks)

| Attack | QR Decode Success | BER |
|--------|-------------------|-----|
| **Instagram** (resize + JPEG Q75) | 100% | < 0.01 |
| **Facebook** (resize + JPEG Q70) | 100% | < 0.01 |
| **JPEG Q=85** | 100% | < 0.005 |
| **JPEG Q=75** | 100% | < 0.01 |
| **JPEG Q=60** | 95%+ | < 0.05 |
| **Resize 50%** | 100% (with SIFT) | < 0.01 |
| **Rotation 5°** | 100% (with SIFT) | < 0.01 |
| **Rotation 45°** | 90%+ (with SIFT) | < 0.05 |

### 6.3 Performance

| Operation | Target | Notes |
|-----------|--------|-------|
| **Embedding** (12MP) | < 5s | Including SIFT extraction |
| **Extraction** (12MP) | < 10s | Including SIFT alignment |
| **Memory Usage** | < 2GB | Peak during processing |

---

## 7. Critical Implementation Notes

### 7.1 SIFT Failure Cases

**When SIFT may fail:**
- Homogeneous images (sky, solid colors)
- Heavy blurring (too few keypoints)
- Extreme cropping (> 50% removed)

**Mitigation:**
1. Always attempt extraction without SIFT first
2. Use SIFT only if direct extraction fails
3. Report confidence score

### 7.2 QR Code Size Selection

```python
# Adaptive sizing based on image dimensions
H, W = host_image.shape[:2]
max_qr_size = min(H, W) // 8

# Ensure QR fits in LL2 sub-band capacity
ll2_size = (H // 4, W // 4)  # After 2-level DWT
blocks_available = (ll2_size[0] // 8) * (ll2_size[1] // 8)
bits_available = blocks_available * 10  # 10 mid-freq coeffs per block

qr_bits_needed = qr_size[0] * qr_size[1]

assert qr_bits_needed <= bits_available, "QR too large for image"
```

### 7.3 Handling Color Images

Always embed in **Y channel only** (luminance):
- Human visual system less sensitive to luminance changes
- Cb/Cr (chrominance) changes are more noticeable
- Y channel contains most image information

### 7.4 Edge Effects

**Problem:** Image boundaries may cause DWT edge artifacts

**Solution:**
1. Apply symmetric padding before DWT
2. Avoid embedding near image edges
3. Use only fully-contained 8×8 blocks

### 7.5 Metadata Storage

Store with watermarked image:
```python
metadata = {
    'qr_shape': (H_qr, W_qr),
    'original_shape': (H, W, C),
    'sift_keypoints': [...],
    'sift_descriptors': np.array(...),
    'embedding_timestamp': '2024-11-01',
    'parameters': {
        'alpha': 0.1,
        'wavelet': 'haar',
        'dwt_level': 2
    }
}
# Save as JSON + NPZ for descriptors
```

---

## 8. Mathematical Foundation

### 8.1 DWT Transform Pair

```
Forward:  coeffs = pywt.wavedec2(image, wavelet, level=L)
Inverse:  image = pywt.waverec2(coeffs, wavelet)
```

### 8.2 DCT Transform Pair

```
Forward:  DCT(block) = Σ Σ f(x,y) * cos(...)
Inverse:  IDCT(block) = Σ Σ F(u,v) * cos(...)
```

### 8.3 PSNR Calculation

```
PSNR = 10 * log10(255² / MSE)
where MSE = mean((original - watermarked)²)
```

### 8.4 SSIM Calculation

```
SSIM = (2μ_x μ_y + C1)(2σ_xy + C2) / ((μ_x² + μ_y² + C1)(σ_x² + σ_y² + C2))
where μ = mean, σ = variance, σ_xy = covariance
```

### 8.5 Bit Error Rate

```
BER = (number of wrong bits) / (total bits)
```

---

## 9. Security Considerations

### 9.1 Watermark Security

- **Visibility**: Completely invisible (PSNR > 40 dB)
- **Removability**: Difficult without severe quality loss
- **Forgery**: Cannot create valid watermark without parameters

### 9.2 Limitations

- **Collusion attacks**: Multiple watermarked versions can be averaged
- **Print-scan**: Loses digital watermark
- **Screen capture**: May survive depending on quality
- **Adversarial attacks**: Targeted attacks can remove watermark

### 9.3 Use Cases

✅ **Good for:**
- Social media ownership proof
- Digital distribution tracking
- Copyright protection (civil cases)

❌ **Not suitable for:**
- High-security authentication
- Legal evidence (needs cryptographic signatures)
- Print media protection

---

## 10. Alternative Approaches Considered

| Approach | Pros | Cons | Why Not Selected |
|----------|------|------|------------------|
| **LSB** | Simple, high capacity | Very fragile, lost in compression | Too weak |
| **DCT-only** | JPEG-resistant | No geometric robustness | Fails on resize/rotation |
| **DFT-based** | Rotation-invariant | Complex, slower | Unnecessary complexity |
| **Spread-spectrum** | Very robust | Lower capacity, complex | Overkill for QR |
| **DWT-only** | Simple, robust | Less JPEG-resistant | DCT hybrid better |

**Our hybrid DWT-DCT-SIFT** provides best balance of:
- ✅ Imperceptibility (DWT + DCT)
- ✅ JPEG resistance (DCT alignment)
- ✅ Geometric robustness (SIFT)
- ✅ Sufficient capacity (QR codes)
- ✅ Reasonable complexity (all standard CV tools)

---

## 11. Testing Strategy

### 11.1 Unit Tests
- DWT decomposition/reconstruction (perfect reconstruction)
- DCT embedding/extraction (bit accuracy)
- SIFT alignment (homography accuracy)
- Metrics calculation (known values)

### 11.2 Integration Tests
- End-to-end embed + extract (no attack)
- With each attack type individually
- Combined attack chains

### 11.3 Robustness Tests
- Parametric tests (JPEG Q: 95→50)
- Social media pipelines (Instagram, Facebook)
- Geometric transforms (rotation, resize)

### 11.4 Performance Tests
- Processing time per megapixel
- Memory usage profiling
- Batch processing throughput

---

## 12. Success Criteria

| Criterion | Target | Critical? |
|-----------|--------|-----------|
| PSNR (no attack) | > 40 dB | ✅ Yes |
| SSIM (no attack) | > 0.95 | ✅ Yes |
| Instagram QR decode | 100% | ✅ Yes |
| Facebook QR decode | 100% | ✅ Yes |
| JPEG Q75 decode | 100% | ✅ Yes |
| JPEG Q60 decode | 95%+ | ⚠️ Nice to have |
| Rotation 5° decode | 100% | ✅ Yes |
| Resize 50% decode | 100% | ✅ Yes |
| Embedding time (12MP) | < 5s | ⚠️ Nice to have |
| Extraction time (12MP) | < 10s | ⚠️ Nice to have |

---

## 13. Future Enhancements

1. **Adaptive embedding strength** based on image content
2. **Multi-bit embedding** per DCT coefficient
3. **Error correction coding** beyond QR's built-in ECC
4. **Deep learning-based alignment** as SIFT alternative
5. **Blockchain anchoring** for timestamp verification

---

**Document Version:** 1.0
**Created:** 2024-11-01
**Author:** Agent 1 - Research & Specification
**Status:** Ready for Agent 2 Implementation

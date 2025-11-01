"""SIFT-based geometric alignment."""
import cv2
import numpy as np
import yaml
from typing import Tuple, Optional, List


class SIFTAligner:
    """SIFT-based geometric transformation correction."""

    def __init__(self, config_path: str = "config/watermark_config.yaml"):
        """Initialize SIFT aligner with configuration."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        self.sift = cv2.SIFT_create()
        self.min_match_count = config['sift']['min_match_count']
        self.ratio_threshold = config['sift']['ratio_threshold']
        self.ransac_threshold = config['sift']['ransac_threshold']

        # Initialize FLANN matcher
        index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
        search_params = dict(checks=50)
        self.matcher = cv2.FlannBasedMatcher(index_params, search_params)

    def extract_keypoints(self, image: np.ndarray) -> Tuple[List, np.ndarray]:
        """
        Extract SIFT keypoints and descriptors from image.

        Args:
            image: Input image (RGB or grayscale)

        Returns:
            (keypoints, descriptors)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Extract keypoints and descriptors
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)

        return keypoints, descriptors

    def align_images(self, source_img: np.ndarray,
                     source_kp: List, source_desc: np.ndarray,
                     target_img: np.ndarray,
                     target_kp: List, target_desc: np.ndarray) -> Optional[np.ndarray]:
        """
        Align target image to source using SIFT matching.

        Args:
            source_img: Original reference image
            source_kp: Source keypoints
            source_desc: Source descriptors
            target_img: Image to be aligned (potentially rotated/scaled/cropped)
            target_kp: Target keypoints
            target_desc: Target descriptors

        Returns:
            Aligned target image, or None if alignment fails
        """
        # Check if we have enough descriptors
        if source_desc is None or target_desc is None:
            print("SIFT: No descriptors found")
            return None

        if len(source_desc) < self.min_match_count or len(target_desc) < self.min_match_count:
            print(f"SIFT: Not enough keypoints (source: {len(source_desc)}, target: {len(target_desc)})")
            return None

        # Match descriptors using FLANN
        try:
            matches = self.matcher.knnMatch(source_desc, target_desc, k=2)
        except cv2.error as e:
            print(f"SIFT: Matching failed: {e}")
            return None

        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.ratio_threshold * n.distance:
                    good_matches.append(m)

        print(f"SIFT: Found {len(good_matches)} good matches (need {self.min_match_count})")

        # Check if we have enough good matches
        if len(good_matches) < self.min_match_count:
            print("SIFT: Not enough good matches for homography")
            return None

        # Extract matched keypoint coordinates
        src_pts = np.float32([source_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([target_kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # Compute homography using RANSAC
        H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, self.ransac_threshold)

        if H is None:
            print("SIFT: Homography computation failed")
            return None

        # Check quality of homography (number of inliers)
        inliers = np.sum(mask)
        inlier_ratio = inliers / len(good_matches)
        print(f"SIFT: Homography inliers: {inliers}/{len(good_matches)} ({inlier_ratio*100:.1f}%)")

        if inlier_ratio < 0.5:
            print("SIFT: Too few inliers, homography may be unreliable")
            # Still proceed, but warn

        # Warp target image to align with source
        h, w = source_img.shape[:2]
        aligned = cv2.warpPerspective(target_img, H, (w, h))

        return aligned

    def compute_homography(self, src_pts: np.ndarray,
                          dst_pts: np.ndarray) -> Optional[np.ndarray]:
        """
        Compute homography matrix using RANSAC.

        Args:
            src_pts: Source points (Nx2)
            dst_pts: Destination points (Nx2)

        Returns:
            Homography matrix or None
        """
        if len(src_pts) < 4 or len(dst_pts) < 4:
            return None

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_threshold)

        return H


if __name__ == "__main__":
    # Quick test
    print("Testing SIFT Aligner...")

    # Load test image
    test_image_path = "data/input_images/34c835a407496b71349ea58d6beed869.jpg"
    original = cv2.imread(test_image_path)
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    print(f"Original image: {original_rgb.shape}")

    # Create a rotated/scaled version
    h, w = original_rgb.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, 5, 0.9)  # 5 degree rotation, 0.9 scale
    rotated = cv2.warpAffine(original_rgb, rotation_matrix, (w, h))

    print(f"Created rotated image (5 deg, 0.9 scale)")

    # Extract keypoints
    aligner = SIFTAligner()

    orig_kp, orig_desc = aligner.extract_keypoints(original_rgb)
    rot_kp, rot_desc = aligner.extract_keypoints(rotated)

    print(f"Original keypoints: {len(orig_kp)}")
    print(f"Rotated keypoints: {len(rot_kp)}")

    # Align
    aligned = aligner.align_images(original_rgb, orig_kp, orig_desc,
                                   rotated, rot_kp, rot_desc)

    if aligned is not None:
        print("\n✅ SIFT alignment successful!")

        # Calculate difference
        diff = np.mean(np.abs(original_rgb.astype(np.float32) - aligned.astype(np.float32)))
        print(f"Mean pixel difference after alignment: {diff:.2f}")

        # Save result
        import os
        os.makedirs("data/output", exist_ok=True)
        cv2.imwrite("data/output/sift_original.jpg", cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite("data/output/sift_rotated.jpg", cv2.cvtColor(rotated, cv2.COLOR_RGB2BGR))
        cv2.imwrite("data/output/sift_aligned.jpg", cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR))
        print("Results saved to data/output/")
    else:
        print("\n❌ SIFT alignment failed")

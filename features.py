"""Shape features for one hand mask (Person 3). Tools: course weeks 5 and 11."""
import cv2
import numpy as np
from scipy import ndimage
from skimage import morphology

FEATURE_NAMES = [
    "area_ratio", "aspect_ratio", "extent", "boundary_ratio",
    "solidity", "convex_diff_ratio", "concavity_count", "largest_concavity_ratio",
    "hole_count", "hole_area_ratio",
    "endpoint_count", "skeleton_length_ratio",
    "centroid_x_rel", "centroid_y_rel", "orient_cos", "orient_sin",
    "nu20", "nu11", "nu02", "nu30", "nu21", "nu12", "nu03",
]

# 8 hit-or-miss kernels: centre on, exactly one neighbour on
ENDPOINT_KERNELS = []
for r, c in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]:
    k = -np.ones((3, 3), dtype=np.int8)
    k[1, 1] = 1
    k[r, c] = 1
    ENDPOINT_KERNELS.append(k)


def count_endpoints(skeleton):
    padded = np.pad(skeleton.astype(np.uint8), 1)
    hits = np.zeros_like(padded)
    for kernel in ENDPOINT_KERNELS:
        hits |= cv2.morphologyEx(padded, cv2.MORPH_HITMISS, kernel)
    return int(hits.sum())


def shape_features(mask):
    """mask: 2-D uint8 (0/255). Returns a float32 vector in FEATURE_NAMES order."""
    if mask is None or mask.ndim != 2:
        raise ValueError("mask must be a 2-D grayscale array")
    binary = (mask > 127).astype(np.uint8)
    area = int(binary.sum())
    if area < 50:                                   # empty / failed segmentation
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    ys, xs = np.nonzero(binary)
    left, top = xs.min(), ys.min()
    crop = binary[top:ys.max() + 1, left:xs.max() + 1]
    h, w = crop.shape
    diag = np.hypot(h, w)

    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    padded = np.pad(crop, 1)
    boundary = cv2.subtract(padded, cv2.erode(padded, kernel))      # internal boundary

    hull = morphology.convex_hull_image(crop > 0)
    hull_area = int(hull.sum())
    difference = (hull & (crop == 0)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(difference, connectivity=8)
    parts = stats[1:, cv2.CC_STAT_AREA]
    big = parts[parts > 0.02 * hull_area]                           # ignore tiny dents

    filled = ndimage.binary_fill_holes(crop > 0)
    holes = (filled & (crop == 0)).astype(np.uint8)
    _, _, hole_stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    hole_areas = hole_stats[1:, cv2.CC_STAT_AREA]
    hole_areas = hole_areas[hole_areas > 0.005 * area]

    skeleton = morphology.skeletonize(crop > 0)

    m = cv2.moments(crop, binaryImage=True)
    theta = 0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])
    # elongation weights the angle: a round shape has no reliable direction
    strength = np.hypot(2 * m["mu11"], m["mu20"] - m["mu02"]) / (m["mu20"] + m["mu02"] + 1e-9)

    values = [
        area / mask.size,
        w / h,
        area / (w * h),
        boundary.sum() / diag,
        area / hull_area,
        (hull_area - area) / hull_area,
        len(big),
        (parts.max() / hull_area) if len(parts) else 0.0,
        len(hole_areas),
        hole_areas.sum() / area,
        count_endpoints(skeleton),
        skeleton.sum() / diag,
        m["m10"] / m["m00"] / w,
        m["m01"] / m["m00"] / h,
        strength * np.cos(2 * theta),
        strength * np.sin(2 * theta),
        m["nu20"], m["nu11"], m["nu02"], m["nu30"], m["nu21"], m["nu12"], m["nu03"],
    ]
    return np.array(values, dtype=np.float32)

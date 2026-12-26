
import cv2
import numpy as np
from skimage.filters import threshold_multiotsu

def is_backlit(bgr, margin=70):
    """True when there is a bright window behind the hand (the hand is then a dark silhouette).
    Rule: the bright part of the TOP half of the image (90th percentile) is much brighter than the
    BOTTOM half (median). It depends on where the light is, not on how bright the whole image is,
    so the brighter / darker augmented copies of an image get the same answer."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h = g.shape[0] // 2
    return float(np.percentile(g[:h], 90)) - float(np.median(g[h:])) > margin

def largest_component(mask, prefer_bottom=False, min_area_ratio=0.02):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    areas = stats[1:, cv2.CC_STAT_AREA].copy()
    if prefer_bottom:
        touches = (stats[1:, cv2.CC_STAT_TOP] + stats[1:, cv2.CC_STAT_HEIGHT]) >= mask.shape[0] - 1
        if touches.any():
            areas = np.where(touches, areas, 0)
    i = int(np.argmax(areas))
    if areas[i] < min_area_ratio * mask.size:
        return np.zeros_like(mask)
    return (labels == i + 1).astype(np.uint8) * 255

def open_close(mask, k=5):
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)

def remove_top_strip(mask, thickness=13, rows=50):
    """Remove thin horizontal bands (the ceiling trim) touching the top of the image."""
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (1, thickness))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    out = mask.copy()
    out[:rows] = opened[:rows]
    return out

def remove_flat_top_bars(mask, thickness=31, min_width=12, max_height=36):
    """Remove the ceiling trim when it is stuck to the hand. Tall parts (hand, fingers) survive a vertical
    opening; what is left over and touches the top edge as a wide, flat piece is the trim."""
    if not mask.any():
        return mask
    tall = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, thickness)))
    tall = cv2.dilate(tall, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    thin = cv2.bitwise_and(mask, cv2.bitwise_not(tall))
    n, lab, st, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
    out = mask.copy()
    for i in range(1, n):
        top, h, w = st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_HEIGHT], st[i, cv2.CC_STAT_WIDTH]
        if top <= 4 and w >= min_width and h <= max_height:   # GrabCut leaves a 3 px border, so 'touching the top' means top <= 4
            out[lab == i] = 0
    return out

def remove_trim_by_color(mask, img, rows=40):
    """Front-lit images only. The wooden ceiling trim is dark and strongly saturated (brown), the lit hand is
    brighter and less saturated. A wide flat piece of that colour touching the top edge is cut away."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    trim = ((hsv[:, :, 1] > 75) & (hsv[:, :, 2] < 135) & (gray < 110)).astype(np.uint8) * 255
    trim[rows:] = 0
    trim = cv2.bitwise_and(trim, mask)
    trim = cv2.morphologyEx(trim, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(trim, connectivity=8)
    cut = np.zeros_like(mask)
    for i in range(1, n):
        top, h, w = st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_HEIGHT], st[i, cv2.CC_STAT_WIDTH]
        if top <= 4 and w >= 25 and h <= rows:
            cut[lab == i] = 255
    if not cut.any():
        return mask
    cut = cv2.dilate(cut, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return cv2.bitwise_and(mask, cv2.bitwise_not(cut))

def fill_small_holes(mask, min_area):
    """Fill enclosed background regions smaller than min_area (noise); keep bigger ones
    (real gaps such as the ring of the letters O, D, F)."""
    inv = cv2.bitwise_not(mask)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist())
    out = mask.copy()
    for i in range(1, n):
        if i not in border and st[i, cv2.CC_STAT_AREA] < min_area:
            out[lab == i] = 255
    return out

def grabcut_refine(bgr, seed, iterations=5):
    h, w = seed.shape
    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    expanded = cv2.dilate(seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=2)
    gc[expanded > 0] = cv2.GC_PR_FGD
    sure = cv2.erode(seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    gc[sure > 0] = cv2.GC_FGD
    b = max(2, int(min(h, w) * 0.015))
    gc[:b], gc[-b:], gc[:, :b], gc[:, -b:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
    if cv2.countNonZero(sure) < 10:
        return seed.copy()
    cv2.setRNGSeed(0)
    try:
        cv2.grabCut(bgr, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return seed.copy()
    return np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

# ---------------------------------------------------------------- stage A (expensive part)
def stage_a(bgr, blur_k=5, use_grabcut=True):
    img = cv2.medianBlur(bgr, blur_k) if blur_k else bgr
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    backlit = is_backlit(img)
    if backlit:
        t = threshold_multiotsu(gray, classes=3)
        raw = (gray <= t[0]).astype(np.uint8) * 255
    else:
        cr = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 1], (5, 5), 0)
        t = threshold_multiotsu(cr, classes=3)
        raw = (cr > t[1]).astype(np.uint8) * 255
    seed = largest_component(open_close(remove_top_strip(raw)), prefer_bottom=not backlit)
    if (not backlit) and use_grabcut and seed.any():
        seed = grabcut_refine(img, seed)
    return seed, backlit

def stage_b(mask, backlit, strip_thickness=17, min_hole_back=80, min_hole_front=200, img=None):
    m = open_close(mask, 3)
    m = remove_top_strip(m, strip_thickness)
    m = remove_flat_top_bars(m)
    if (not backlit) and img is not None:
        m = remove_trim_by_color(m, img)
    m = largest_component(m, prefer_bottom=not backlit)
    return fill_small_holes(m, min_hole_back if backlit else min_hole_front)



def crop_wrist(mask, k=1.3):
    """Cut the forearm: the hand (palm + fingers) is kept, the arm is removed.
    1. palm centre c = the point deepest inside the mask (max of the distance transform), r = its distance.
    2. the arm leaves the image through the border side that has the most mask pixels
       (direction d = from c to the middle of those pixels).
    3. every pixel further than k*r from c along d is removed (a straight cut across the wrist).
    If the mask does not touch the border (no arm visible) nothing is cut."""
    if not mask.any():
        return mask
    # pad with background so the image border counts as an edge (otherwise the 'deepest point'
    # slides to the corner where the arm leaves the picture)
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dt = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    r = float(dt.max())
    if r < 4:
        return mask
    cy, cx = np.unravel_index(int(np.argmax(dt)), dt.shape)
    h, w = mask.shape
    sides = {
        "bottom": mask[-1, :] > 0, "top": mask[0, :] > 0,
        "left": mask[:, 0] > 0, "right": mask[:, -1] > 0,
    }
    
    if sides["bottom"].sum() >= 0.8 * r:
        side = "bottom"
    else:
        side = max(sides, key=lambda s: sides[s].sum())
    idx = np.nonzero(sides[side])[0]
    if len(idx) < 0.5 * r:                       # only a tiny contact with the border: not an arm
        return mask
    mid = float(idx.mean())
    ex, ey = {"bottom": (mid, h - 1), "top": (mid, 0), "left": (0, mid), "right": (w - 1, mid)}[side]
    d = np.array([ex - cx, ey - cy], np.float32)
    n = np.linalg.norm(d)
    if n < 1e-3:
        return mask
    d /= n
    yy, xx = np.mgrid[0:h, 0:w]
    proj = (xx - cx) * d[0] + (yy - cy) * d[1]
    out = mask.copy()
    out[proj > k * r] = 0
    return largest_component(out)


def segment_hand(bgr_img, crop=True):
    """Return the hand mask (uint8, 0/255). crop=True removes the forearm (hand only)."""
    a, backlit = stage_a(bgr_img)
    m = stage_b(a, backlit, img=cv2.medianBlur(bgr_img, 5))
    return crop_wrist(m) if crop else m

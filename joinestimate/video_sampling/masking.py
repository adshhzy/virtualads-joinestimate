"""Native-image exclusions and inexpensive grass-color screening for video sampling."""
from pathlib import Path

import cv2
import numpy as np

from ..matching.sift_occlusions import bbox_mask
from ..geometry.projection import project


def _native_image(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or min(image.shape[:2]) < 1):
        raise ValueError("Expected a native HxWx3 uint8 BGR frame")
    return image.shape[:2]


def _boxes(boxes):
    array = np.asarray([] if boxes is None else boxes, dtype=float)
    if array.size == 0:
        return np.empty((0, 4), dtype=float)
    if array.ndim == 1 and array.shape == (4,):
        array = array.reshape(1, 4)
    if (array.ndim != 2 or array.shape[1] != 4 or not np.isfinite(array).all()
            or np.any(array[:, 2:] < array[:, :2])):
        raise ValueError("Expected finite ordered native-pixel xyxy rectangles")
    return array


def exclusion_mask(image_bgr, person_boxes=(), graphics_rectangles=(), *, extra_mask=None):
    """Return combined native xyxy rectangles and their padded boolean exclusion.

    Rectangles use the existing SIFT 7-pixel padding. Pass the returned boxes to
    white-line detection as well as the raster to feature filtering.
    """
    height, width = _native_image(image_bgr)
    boxes = np.vstack((_boxes(person_boxes), _boxes(graphics_rectangles)))
    blocked = bbox_mask(width, height, boxes).astype(bool)
    if extra_mask is not None:
        extra = np.asarray(extra_mask)
        if extra.shape != (height, width) or extra.dtype.kind not in "bui":
            raise ValueError("extra_mask must be a native HxW boolean or integer exclusion")
        blocked |= extra != 0
    return boxes, blocked


def pitch_mask(frame, pitch_length_m, pitch_width_m):
    """Rasterize a dense distorted ground perimeter using the fitted pitch dimensions.

    ``frame`` supplies native image_bgr, K, w2c and OpenCV dist_coeffs. An invalid
    or horizon-crossing projection returns an empty mask instead of a false region.
    """
    h, w = _native_image(frame['image_bgr'])
    dimensions = np.array([pitch_length_m, pitch_width_m], dtype=float)
    if not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError('Pitch dimensions must be finite and positive')
    K, pose = np.asarray(frame['K'], dtype=float), np.asarray(frame['w2c'], dtype=float)
    distortion = np.asarray(frame['dist_coeffs'], dtype=float).reshape(-1)
    if (K.shape != (3, 3) or pose.shape != (4, 4) or not 1 <= len(distortion) <= 5
            or not all(np.isfinite(a).all() for a in (K, pose, distortion))):
        raise ValueError('Expected finite K, w2c and distortion coefficients')
    a, b = dimensions/2.
    t = np.linspace(0, 1, 100, endpoint=False)
    xy = np.concatenate([np.c_[-a+2*a*t, np.full_like(t, -b)], np.c_[np.full_like(t, a), -b+2*b*t],
                         np.c_[a-2*a*t, np.full_like(t, b)], np.c_[np.full_like(t, -a), b-2*b*t]])
    world = np.c_[xy, np.zeros(len(xy))]
    depth = world @ pose[2, :3]+pose[2, 3]
    pts = project(world, K, pose, distortion)
    mask = np.zeros((h, w), np.uint8)
    if (depth > 0).all() and np.isfinite(pts).all() and abs(pts).max() < 1.e6:
        cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def large_field_objects(frame, pitch_length_m, pitch_width_m):
    """Find compact large non-grass occluders while removing narrow pitch markings.

    Returns native xyxy exclusion rectangles and an audit. This conservative color
    policy supplements person/graphic masks; it does not classify camera views.
    """
    image = frame['image_bgr']
    h, _ = _native_image(image)
    scale = h/1080.
    field = pitch_mask(frame, pitch_length_m, pitch_width_m)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    grass = ((hsv[:, :, 0] >= 26) & (hsv[:, :, 0] <= 100) &
             (hsv[:, :, 1] >= 25) & (hsv[:, :, 2] >= 25))
    non_grass = (field & ~grass).astype(np.uint8)
    close = max(3, round(9*scale)) | 1
    opening = max(5, round(15*scale)) | 1
    non_grass = cv2.morphologyEx(non_grass, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    non_grass = cv2.morphologyEx(non_grass, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (opening, opening)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(non_grass, 8)
    boxes, components = [], []
    for label in range(1, count):
        x, y, bw, bh, area = map(int, stats[label])
        fill = area/(bw*bh)
        if (area < 900*scale*scale or min(bw, bh) < 24*scale or max(bw, bh)/min(bw, bh) > 8
                or fill < .45 or area > max(1, field.sum())*.12):
            continue
        boxes.append([x, y, x+bw, y+bh])
        components.append(dict(xyxy=boxes[-1], area=area, fill_fraction=fill))
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    _, covered = exclusion_mask(image, (), boxes)
    coverage = float((covered & field).sum()/max(1, field.sum()))
    rejected = None
    if coverage > .20:
        boxes = np.empty((0, 4))
        rejected = 'excessive_non_grass_area'
    return boxes, dict(components=components, field_pixels=int(field.sum()), coverage_fraction=coverage,
                       rejected=rejected, method='field_hsv_non_grass_close9_open15_components')


def grass_fraction(image_bgr, *, exclusion=None, max_width=320):
    """Fraction of unmasked pixels satisfying a broad green-grass color rule."""
    height, width = _native_image(image_bgr)
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 1:
        raise ValueError("max_width must be a positive integer")
    size = min(width, max_width), max(1, round(height * min(1., max_width/width)))
    thumbnail = cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2HSV)
    # Wide hue limits tolerate warm lighting; this is a color prefilter.
    green = ((hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 100) &
             (hsv[:, :, 1] >= 25) & (hsv[:, :, 2] >= 30))
    visible = np.ones(green.shape, dtype=bool)
    if exclusion is not None:
        mask = np.asarray(exclusion)
        if mask.shape != (height, width) or mask.dtype.kind not in "bui":
            raise ValueError("exclusion must be a native HxW boolean or integer mask")
        visible &= cv2.resize((mask != 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) == 0
    count = int(visible.sum())
    return float(green[visible].mean()) if count else 0.


def scene_audit(image_bgr, *, min_grass_fraction=.15, exclusion=None):
    """Report the color-screen decision; successful PTZ/SIFT fitting is still required."""
    if not np.isfinite(min_grass_fraction) or not 0 <= min_grass_fraction <= 1:
        raise ValueError("min_grass_fraction must lie in [0,1]")
    fraction = grass_fraction(image_bgr, exclusion=exclusion)
    return dict(grass_fraction=fraction, min_grass_fraction=float(min_grass_fraction),
                passed=bool(fraction >= min_grass_fraction), method="hsv_color_fraction")


class UltralyticsPersons:
    """Lazily load a local COCO model and return class-0 xyxy in source pixels."""

    def __init__(self, weight_path, *, device="cuda", confidence=.25, image_size=640):
        self.weight_path = Path(weight_path)
        if not self.weight_path.is_file():
            raise FileNotFoundError(self.weight_path)
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must lie in [0,1]")
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
            raise ValueError("image_size must be a positive integer")
        self.device = device
        self.confidence = float(confidence)
        self.image_size = image_size
        self._model = None

    def __call__(self, image_bgr):
        _native_image(image_bgr)
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(str(self.weight_path))
        result = self._model.predict(source=image_bgr, imgsz=self.image_size, classes=[0],
                                     conf=self.confidence, device=self.device, verbose=False)[0]
        if result.boxes is None:
            return np.empty((0, 4), dtype=float)
        return _boxes(result.boxes.xyxy.detach().cpu().numpy()).copy()

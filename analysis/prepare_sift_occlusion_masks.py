"""Prepare supplemental broadcast-graphics masks for the 52 reviewed Yueyang–Xiangtan frames.

Run with env/lightglue/Scripts/python.exe, which can read the original NPYs.
The matching code reads person boxes from each NPY and combines them with
the broadcast masks in original image coordinates.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


DATA = Path("D:/work_data/virtualAds_data")
FRAME_SIZE = (1920, 1080)
# Original distorted image coordinates; both corners are included. The
# rectangles enclose antialiased/translucent edges as well as opaque pixels.
PANELS = (
    ("lower-center score", (8130, 11502), (395, 832, 1550, 982)),
    ("player nameplate", (13318,), (143, 848, 697, 988)),
    ("sponsor ribbon", (145144,), (105, 830, 1255, 984)),
    ("substitution list", (151438, 151449, 151645, 151659, 151662, 151668),
     (122, 728, 673, 996)),
)
TICKER = {
    8130, 8442, 8446, 8773, 11502, 12124, 12348, 145144, 145150,
    151406, 151438, 151449, 151645, 151659, 151662, 151668, 152657, 152927,
    153798, 153884,
}
QA_FRAMES = (8130, 11502, 13318, 39934, 61735, 145144, 145150, 151438, 151645)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graphic_mask(frame_id, shape):
    regions = [(name, box) for name, ids, box in PANELS if frame_id in ids]
    if frame_id in TICKER:
        regions.append(("bottom ticker", (0, 988, shape[1] - 1, shape[0] - 1)))
    mask = np.zeros(shape, np.uint8)
    for _, box in regions:
        cv2.rectangle(mask, box[:2], box[2:], 255, -1)
    return mask, [{"name": name, "xyxy": list(box)} for name, box in regions]


def review_tile(image, graphics, tracked, frame_id, regions):
    tile = image.copy()
    active = graphics != 0
    tile[active] = np.rint(tile[active] * .45 + np.array([165, 45, 235]) * .55).astype(np.uint8)
    for x0, y0, x1, y1 in np.rint(tracked).astype(int):
        cv2.rectangle(tile, (x0, y0), (x1, y1), (125, 240, 80), 2)
    result = np.zeros((338, 520, 3), np.uint8)
    result[:293] = cv2.resize(tile, (520, 293), interpolation=cv2.INTER_AREA)
    text = str(frame_id) + "   " + ", ".join(r["name"] for r in regions)
    cv2.putText(result, text, (8, 321), cv2.FONT_HERSHEY_SIMPLEX, .54, (250, 250, 250), 1, cv2.LINE_AA)
    return result


def prepare(data, out):
    indexed = {}
    for path in sorted((data / "warmup_frames_dir").glob("*.npy")):
        frame = np.load(path, allow_pickle=True).item()
        index = int(frame["index"])
        if index in indexed:
            raise ValueError(f"Duplicate frame {index}")
        box_field = "bboxes" if frame.get("bboxes") is not None else "bbox"
        boxes = np.asarray(frame[box_field], dtype=float).reshape(-1, 4)
        if not np.isfinite(boxes).all():
            raise ValueError(f"Invalid source person boxes in {path}")
        indexed[index] = (path, box_field, boxes)
    annotated = TICKER | {k for _, ids, _ in PANELS for k in ids}
    if len(indexed) != 52 or not annotated.issubset(indexed) or not set(QA_FRAMES).issubset(indexed):
        raise ValueError("Expected the 52 recorded frames, including all reviewed graphics and QA examples.")
    out.mkdir(parents=True, exist_ok=True)
    tiles, rows = {}, []
    for k, (source_npy, box_field, boxes) in sorted(indexed.items()):
        source_image = data / "warmup_frames" / f"{k:05d}.png"
        image = cv2.imread(str(source_image), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2][::-1] != FRAME_SIZE:
            raise ValueError(f"Unexpected source image size for {k}")
        mask, regions = graphic_mask(k, image.shape[:2])
        path = out / f"{k:05d}.png"
        if not cv2.imwrite(str(path), mask):
            raise OSError(f"Failed to write {path}")
        actual = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if actual.dtype != np.uint8 or not np.array_equal(actual, mask):
            raise ValueError(f"Mask PNG roundtrip failed for {k}")
        rows.append(dict(
            frame_id=k, image=source_image.relative_to(data).as_posix(), image_sha256=sha256(source_image),
            npy=source_npy.relative_to(data).as_posix(), npy_sha256=sha256(source_npy),
            filename=path.name, sha256=sha256(path), graphics=regions,
            source_person_box_field=box_field, source_person_box_count=len(boxes),
            graphics_pixels=int(cv2.countNonZero(mask))))
        if k in QA_FRAMES:
            tiles[k] = review_tile(image, mask, boxes, k, regions)
    sheet = np.vstack([np.hstack([tiles[k] for k in QA_FRAMES[i:i + 3]]) for i in range(0, 9, 3)])
    legend = np.zeros((45, sheet.shape[1], 3), np.uint8)
    cv2.putText(legend, "Magenta fill = broadcast PNG   |   Green outline = person box from original frame NPY (QA overlay)",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .62, (245, 245, 245), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(out / "qa_examples.jpg"), np.vstack([legend, sheet])):
        raise OSError("Failed to write the source-image review sheet")
    manifest = dict(
        dataset="Yueyang vs Xiangtan warmup frames", frame_count=len(rows), width=1920, height=1080,
        mask_contract="Single-channel uint8. A value of 255 marks a reviewed broadcast graphic in original distorted image coordinates. A value of 0 leaves the pixel clear in this layer. Person masks are read separately from each original frame NPY.",
        graphics_review="Reviewed all 52 full frames and lower-left crops. Inclusive xyxy rectangles conservatively enclose the identified broadcast graphics and transparent edges. The ticker starts near y=992 on the 20 identified frames. Its mask begins at y=988.",
        qa_person_box_source="Original frame bboxes, with bbox accepted as an alias. Green outlines display those source boxes in the QA contact sheet.",
        panel_annotations=[dict(name=name, frame_ids=ids, xyxy=box) for name, ids, box in PANELS],
        ticker_review_complete=True, ticker_frames=sorted(TICKER), opencv=cv2.__version__, script_sha256=sha256(Path(__file__)),
        qa="qa_examples.jpg", frames=rows,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote and verified {len(rows)} native-frame masks in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.out or args.data / "sift_broadcast_masks")

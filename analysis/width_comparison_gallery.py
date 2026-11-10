"""Build the offline 52-frame gallery from the two full pitch-width fits."""

import argparse
import json
from pathlib import Path


FOCUS_IDS = (39934, 13788, 151406, 151438, 151449, 52006, 52038, 52055, 52104)


def write_gallery(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "frames.json").read_text(encoding="utf-8"))
    focus = json.loads((directory / "focus/focus.json").read_text(encoding="utf-8"))
    analysis = json.loads((directory / "eight_frames/focus.json").read_text(encoding="utf-8"))["conditions"]["full"]
    frames = sorted(manifest["frames"], key=lambda frame: int(frame["frame_id"]))
    ids = {int(frame["frame_id"]) for frame in frames}
    focus_ids = {int(frame["frame_id"]) for frame in focus["frames"]}
    if len(frames) != 52 or len(ids) != len(frames):
        raise ValueError("The comparison requires 52 distinct fitted frames")
    if len(focus["frames"]) != len(FOCUS_IDS) or focus_ids != set(FOCUS_IDS) or not focus_ids <= ids:
        raise ValueError("The paint comparison requires 39934 and the eight strict near-line frames")

    step_names = ("geometry_only_shift_y_px", "refit_shift_y_px", "total_shift_y_px")
    steps = {
        row["frame_id"]: [row[key] for key in step_names]
        for row in [*analysis["frames"], analysis["target_manual"]]
    }
    if steps.keys() != focus_ids:
        raise ValueError("Expected full-fit projection shifts for the same nine focus frames")
    payload = {
        "frames": frames,
        "focus": focus["frames"],
        "focus_ids": FOCUS_IDS,
        "steps": steps,
        "sift_csv": manifest["sift_correspondences"],
    }
    embedded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    embedded = embedded.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("__WIDTH_GALLERY_DATA__") != 1:
        raise ValueError("Expected one JSON placeholder in the gallery template")
    output = directory / "index.html"
    temporary = directory / "index.html.tmp"
    temporary.write_text(template.replace("__WIDTH_GALLERY_DATA__", embedded), encoding="utf-8")
    temporary.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Comparison directory with rendered frames and both focus analyses")
    print(write_gallery(parser.parse_args().directory))

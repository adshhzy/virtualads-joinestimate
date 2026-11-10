"""Report exactly which global observations changed at ingestion; never edit the warmup files."""
import argparse
import csv
from pathlib import Path

import numpy as np


def inputs(root):
    cache = np.load(root / "analysis/solver_benchmark/problem.npy", allow_pickle=True).item()
    gb = cache["estimate_kwargs"]["gb_matching_dict"]
    rows = {}
    for i, fid in enumerate(cache["frame_ids"]):
        mask = np.asarray(gb["kpidx"][i]).reshape(-1) == 51
        if mask.any():
            if mask.sum() != 1:
                raise ValueError(f"Multiple ID 51 observations in frame {fid}")
            rows[int(fid)] = (gb["pts3d"][i][mask][0], gb["pts2d"][i][mask][0])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    args = parser.parse_args()
    old, new = inputs(args.old), inputs(args.new)
    if old.keys() != new.keys():
        raise ValueError("Frame IDs with a 51 observation differ")
    rows = []
    for f in sorted((args.data / "warmup_frames_dir").glob("*.npy")):
        d = np.load(f, allow_pickle=True).item()
        fid = int(d["index"])
        if fid not in new:
            continue
        mask = np.asarray(d["kpidx"]).reshape(-1) == 51
        source = d["pts3d"][mask][0]
        previous, prev_uv = old[fid]
        target, uv = new[fid]
        np.testing.assert_array_equal(previous, source)
        np.testing.assert_array_equal(prev_uv, uv)
        np.testing.assert_array_equal(uv, d["pts2d"][mask][0])
        # The eight fitted points can carry a nonzero y while already lying on the correct radius.
        np.testing.assert_allclose(np.linalg.norm(target[:2]), 9.15, rtol=0, atol=1e-5)
        if not np.array_equal(target, source):
            np.testing.assert_allclose(source, [9., 0., 0.], rtol=0, atol=1e-6)
            np.testing.assert_allclose(target, [9.15, 0., 0.], rtol=0, atol=1e-6)
        rows.append(dict(frame_id=fid, source_file=f.name, old_xyz_m=" ".join(map(str, source)),
                         new_xyz_m=" ".join(map(str, target)), new_radius_m=np.linalg.norm(target[:2]),
                         observed_x_px=uv[0], observed_y_px=uv[1],
                         corrected=int(not np.array_equal(target, source))))
    if len(rows) != len(new):
        raise ValueError("Missing warmup source file for cached 51 observation")
    output = args.new / "center_circle_comparison/keypoint_51.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda row: row["frame_id"]))
    print(f"{sum(r['corrected'] for r in rows)} of {len(rows)} corrected -> {output}")


if __name__ == "__main__":
    main()

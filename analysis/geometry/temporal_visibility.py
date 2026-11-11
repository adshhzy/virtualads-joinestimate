"""Audit repeatability of white-paint evidence in registered neighboring video frames.

Warmup index identifies its PNG, not a decoded ordinal in this MP4. On-screen
clocks provide search hints. Only use recovered anchors that pass image checks.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from analysis.lsd_audit.audit_stripes import measure

# Transcribed from the source PNGs. Omit unreadable clocks instead of guessing.
CLOCKS = """
8130 20:48:01 8442 20:48:20 8446 20:48:20 8773 20:48:33 12124 20:50:47
12348 20:50:58 12968 20:51:23 13189 20:51:32 13714 20:51:53 13777 20:51:55
13788 20:51:56 14312 20:52:17 14330 20:52:17 14344 20:52:18 14358 20:52:19
14382 20:52:19 14414 20:52:21 38240 20:20:42 39873 20:21:05 39934 20:21:06
39977 20:21:06 50528 20:23:33 52006 20:23:54 52038 20:23:54 52055 20:23:54
52104 20:23:55 55174 20:24:38 56137 20:24:51 58210 20:25:20 58334 20:25:22
61729 20:26:09 61735 20:26:09 65288 20:26:58 65567 20:27:02 145144 20:45:29
145150 20:45:30 151406 20:46:57 151438 20:46:57 151449 20:46:57 151645 20:47:00
151659 20:47:00 151662 20:47:00 151668 20:47:00 152657 20:47:14 152927 20:47:18
153798 20:47:30 153884 20:47:31
"""
LAGS = (-10, -4, 4, 10)


def thumbnail(image):
    return cv2.resize(image, (240, 135), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )


def edge_corr(a, b):
    def edges(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_32F).ravel()

    return float(np.corrcoef(edges(a), edges(b))[0, 1])


def align_video(cap, src, clock, fps):
    hour, minute, second = map(int, clock.split(":"))
    approx = round(
        fps * (hour * 3600 + minute * 60 + second - (19 * 3600 + 31 * 60 + 49))
    )
    lo = approx - round(2 * fps)
    hi = approx + round(2 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    target = thumbnail(src)
    best = (np.inf, None, None)
    for ordinal in range(lo, hi + 1):
        ok, img = cap.read()
        if not ok:
            break
        small = thumbnail(img)
        err = float(np.abs(small - target).mean())
        if err < best[0]:
            best = (err, ordinal, small)
    if best[1] is None:
        raise ValueError(f"No readable frames near {clock}")
    error, ordinal, small = best
    corr = edge_corr(target, small)
    return dict(
        ordinal=ordinal,
        thumbnail_mae=error,
        edge_correlation=corr,
        accepted=error <= 6 and corr >= 0.96,
    )


def image_tracks(anchor, boxes):
    small = cv2.resize(anchor, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(small.astype(np.float32))
    mask = cv2.dilate(
        (g - (r + b) / 2 > 4).astype(np.uint8) * 255, np.ones((9, 9), np.uint8)
    )
    mask[:40] = mask[-38:] = 0
    for x0, y0, x1, y1 in (np.asarray(boxes).reshape(-1, 4) * 0.5).astype(int):
        cv2.rectangle(mask, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), 0, -1)
    tracks = cv2.goodFeaturesToTrack(gray, 1800, 0.007, 6, mask=mask)
    return gray, tracks


def transform(points, H):
    return cv2.perspectiveTransform(
        np.asarray(points, dtype="d").reshape(-1, 1, 2), H
    ).reshape(-1, 2)


def register(gray, tracks, image):
    if tracks is None or len(tracks) < 70:
        return None, None, dict(reason="insufficient_corners")
    other = cv2.cvtColor(
        cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    opts = dict(winSize=(25, 25), maxLevel=3)
    dst, ok1, _ = cv2.calcOpticalFlowPyrLK(gray, other, tracks, None, **opts)
    reverse, ok2, _ = cv2.calcOpticalFlowPyrLK(other, gray, dst, None, **opts)
    good = (
        (ok1.ravel() != 0)
        & (ok2.ravel() != 0)
        & (np.linalg.norm((reverse - tracks)[:, 0], axis=1) < 1)
    )
    a, b = tracks[good, 0] * 2, dst[good, 0] * 2
    if len(a) < 70:
        return None, None, dict(reason="too_few_forward_backward")
    train = np.arange(len(a)) % 5 != 0
    H, flag = cv2.findHomography(a[train], b[train], cv2.RANSAC, 2.5)
    if H is None or flag is None:
        return None, None, dict(reason="degenerate_warp")
    kept = flag.ravel().astype(bool)
    coverage = len(np.unique((a[train][kept] // [480, 360]).astype(int), axis=0))
    hold = np.linalg.norm(transform(a[~train], H) - b[~train], axis=1)
    p90 = float(np.percentile(hold, 90))
    held_ok = hold <= 3
    info = dict(
        inliers=int(kept.sum()),
        ratio=float(kept.mean()),
        cells=coverage,
        held_p90_px=p90,
        held_median_px=float(np.median(hold)),
        held_fraction_3px=float(held_ok.mean()),
    )
    # Moving players/advertising are allowed to fail the global warp. Demand
    # independent local registration evidence before corroborating any sample.
    if (
        kept.sum() < 35
        or kept.mean() < 0.55
        or coverage < 6
        or held_ok.mean() < 0.6
        or np.median(hold) > 2
    ):
        info["reason"] = "registration_quality"
        return None, None, info
    info["reason"] = "accepted"
    return H, (cv2.convexHull(a[train][kept]), a[~train], hold), info


def summarize(out, confidence_table, anchors, registrations, evidence):
    with confidence_table.open(encoding="utf-8-sig", newline="") as f:
        tiers = {
            (int(r["frame"]), r["marking"], int(r["sample"])): r["tier"]
            for r in csv.DictReader(f)
        }
    points = defaultdict(list)
    for row in evidence:
        points[row["frame"], row["mark"], row["sample"]].append(row)
    by_tier = {}
    for tier in ("high", "review", "unknown"):
        subset = [rows for key, rows in points.items() if tiers[key] == tier]
        offsets = []
        two_sided = 0
        for rows in subset:
            measured = [r for r in rows if r["status"] == "supported"]
            if measured:
                offsets.append(
                    float(np.median([abs(r["mapped_offset"]) for r in measured]))
                )
            near = [r["lag"] for r in measured if abs(r["mapped_offset"]) <= 3]
            two_sided += any(lag < 0 for lag in near) and any(lag > 0 for lag in near)
        by_tier[tier] = dict(
            samples_with_a_local_warp=len(subset),
            with_neighbor_paint=len(offsets),
            within_3px=sum(x <= 3 for x in offsets),
            both_sides_3px=two_sided,
            median_offset=float(np.median(offsets)) if offsets else None,
        )
    accepted = [a for a in anchors if a["accepted"]]
    result = dict(
        anchors=len(accepted),
        all_anchors_min_edge_correlation=min(
            (a["edge_correlation"] for a in accepted), default=None
        ),
        registered=sum(r["reason"] == "accepted" for r in registrations),
        tested=len(registrations),
        eligible_sample_count=len(points),
        represented_anchors=len({key[0] for key in points}),
        tiers=by_tier,
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def render_examples(data, out, anchors):
    from PIL import Image, ImageDraw

    with (out.parent / "lsd_audit/confidence_rows.csv").open(encoding="utf-8-sig") as f:
        samples = {
            (int(r["frame"]), r["marking"], int(r["sample"])): r
            for r in csv.DictReader(f)
        }
    boxes = {}
    for path in (data / "warmup_frames_dir").glob("*.npy"):
        rec = np.load(path, allow_pickle=True).item()
        boxes[int(rec["index"])] = rec["bboxes"]
    ordinals = {a["frame"]: a["ordinal"] for a in anchors if a["accepted"]}
    cap = cv2.VideoCapture(
        str(next(data.glob("*.mp4"))), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4]
    )
    canvas = Image.new("RGB", (3 * 248, 2 * 225 + 25), "#202832")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (6, 4),
        "Blue ring: mapped LSD sample. Orange cross: measured paint center. Original-pixel offsets.",
        fill="white",
    )
    for i, key in enumerate(
        ((8773, "Side line right", 1), (39934, "Middle circle", 8))
    ):
        fid, mark, _ = key
        p = samples[key]
        point = np.array([float(p["x"]), float(p["y"])])
        n = np.array([float(p["nx"]), float(p["ny"])])
        t = np.array([-n[1], n[0]])
        cap.set(cv2.CAP_PROP_POS_FRAMES, ordinals[fid] - 4)
        frames = {}
        for k in range(-4, 5):
            ok, frame = cap.read()
            if ok and k in (-4, 0, 4):
                frames[k] = frame
        gray, tracks = image_tracks(frames[0], boxes[fid])
        for j, lag in enumerate((-4, 0, 4)):
            bgr = frames[lag]
            H = np.eye(3) if lag == 0 else register(gray, tracks, bgr)[0]
            if H is None:
                continue
            q, tip = transform([point, point + t], H)
            tangent = tip - q
            normal = np.array([tangent[1], -tangent[0]]) / np.linalg.norm(tangent)
            m = measure(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), q, normal)
            origin = np.rint(q).astype(int) - [58, 43]
            crop = cv2.getRectSubPix(
                bgr, (117, 87), tuple((origin + [58, 43]).astype(float))
            )
            img = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            target = tuple(np.rint((q - origin) * 2 + 0.5).astype(int))
            cv2.circle(img, target, 6, (255, 150, 35), 1, cv2.LINE_AA)
            if m["status"] == "supported":
                paint = tuple(
                    np.rint((q + m["offset_px"] * normal - origin) * 2 + 0.5).astype(
                        int
                    )
                )
                cv2.drawMarker(
                    img, paint, (0, 100, 255), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA
                )
                offset = f"{m['offset_px']:+.1f}px"
            else:
                offset = m["status"]
            x, y = j * 248 + 6, i * 225 + 28
            draw.text((x, y), f"{fid:05d}  {mark}", fill="white")
            canvas.paste(
                Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (x, y + 17)
            )
            draw.text(
                (x, y + 194),
                f"video {ordinals[fid] + lag} / {lag:+d}   {offset}",
                fill="white",
            )
    cap.release()
    canvas.save(out / "time_examples.jpg", quality=95)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    p.add_argument(
        "--figure-only",
        action="store_true",
        help="Render verified examples from saved alignment.",
    )
    opts = p.parse_args()
    cv2.setNumThreads(1)
    data = opts.data
    out = data / "joint_refine_result/analysis/temporal_visibility"
    out.mkdir(parents=True, exist_ok=True)
    if opts.figure_only:
        render_examples(data, out, json.loads((out / "alignment.json").read_text()))
        return
    boxes = {}
    for path in (data / "warmup_frames_dir").glob("*.npy"):
        record = np.load(path, allow_pickle=True).item()
        boxes[int(record["index"])] = record["bboxes"]
    observations = defaultdict(list)
    table = data / "joint_refine_result/analysis/lsd_audit/stripe_profiles.csv"
    with table.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            observations[int(row["frame"])].append(row)
    cap = cv2.VideoCapture(
        str(next(data.glob("*.mp4"))), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4]
    )
    if not cap.isOpened():
        raise RuntimeError("Cannot read MP4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    pairs = CLOCKS.split()
    anchors = []
    registrations = []
    evidence = []
    for sid, clock in zip(pairs[::2], pairs[1::2]):
        fid = int(sid)
        src = cv2.imread(str(data / "warmup_frames" / f"{fid:05d}.png"))
        alignment = align_video(cap, src, clock, fps)
        anchors.append(dict(frame=fid, clock=clock, **alignment))
        if not alignment["accepted"]:
            continue
        ordinal = alignment["ordinal"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, ordinal + min(LAGS))
        images = {}
        for lag in range(min(LAGS), max(LAGS) + 1):
            ok, img = cap.read()
            if ok and (lag in LAGS or lag == 0):
                images[lag] = img
        if 0 not in images:
            continue
        gray, tracks = image_tracks(images[0], boxes[fid])
        rows = observations[fid]
        pts = np.array([[float(r["x"]), float(r["y"])] for r in rows])
        normals = np.array([[float(r["nx"]), float(r["ny"])] for r in rows])
        tangent = np.column_stack((-normals[:, 1], normals[:, 0]))
        for lag in LAGS:
            if lag not in images:
                continue
            H, local, info = register(gray, tracks, images[lag])
            registrations.append(dict(frame=fid, lag=lag, **info))
            if H is None:
                continue
            pred = transform(pts, H)
            mapped_tangent = transform(pts + tangent, H) - pred
            normal = np.column_stack((mapped_tangent[:, 1], -mapped_tangent[:, 0]))
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            rgb = cv2.cvtColor(images[lag], cv2.COLOR_BGR2RGB)
            inv = np.linalg.inv(H)
            for r, source_pt, pos, n in zip(rows, pts, pred, normal):
                hull, held, held_err = local
                nearby = held_err[np.linalg.norm(held - source_pt, axis=1) < 200]
                if (
                    cv2.pointPolygonTest(hull, tuple(source_pt), False) < 0
                    or len(nearby) < 2
                    or np.median(nearby) > 2.5
                    or (nearby <= 3).sum() < 2
                ):
                    continue
                m = measure(rgb, pos, n)
                offset = None
                if m["status"] == "supported":
                    source = transform(pos + n * m["offset_px"], inv)[0]
                    offset = float(
                        (source - [float(r["x"]), float(r["y"])])
                        @ [float(r["nx"]), float(r["ny"])]
                    )
                evidence.append(
                    dict(
                        frame=fid,
                        lag=lag,
                        mark=r["marking"],
                        sample=int(r["sample"]),
                        source=r["status"],
                        kind=r["kind"],
                        inside_box=r["inside_box"],
                        source_offset=r["offset_px"],
                        status=m["status"],
                        mapped_offset=offset,
                    )
                )
    cap.release()
    (out / "alignment.json").write_text(json.dumps(anchors, indent=2))
    (out / "registration.json").write_text(json.dumps(registrations, indent=2))
    if evidence:
        with (out / "neighbor_profiles.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(evidence[0]))
            writer.writeheader()
            writer.writerows(evidence)
    summarize(
        out, table.with_name("confidence_rows.csv"), anchors, registrations, evidence
    )
    print(
        "anchors",
        sum(a["accepted"] for a in anchors),
        "/",
        len(anchors),
        "registration",
        Counter(r["reason"] for r in registrations),
    )


if __name__ == "__main__":
    main()

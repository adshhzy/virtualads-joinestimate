"""Paired, synthetic photometric controls on measured-high real stripe patches."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.lsd_audit.audit_stripes import measure
from analysis.lsd_audit.confidence_study import classify, parallel_evidence


RADIUS = 72
VARIANTS = ("original", "normal_blur_13", "tangent_blur_13", "contrast_25",
            "paint_removed", "white_disk", "normal_shift_3")


def translated(rgb, direction, offset):
    matrix = np.array([[1, 0, offset * direction[0]], [0, 1, offset * direction[1]]], dtype=np.float32)
    return cv2.warpAffine(rgb, matrix, rgb.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def motion_blur(rgb, direction):
    return np.rint(np.mean([translated(rgb, direction, t) for t in range(-6, 7)], axis=0)).astype(np.uint8)


def perturbations(rgb, point, normal, reference):
    tangent = np.array([-normal[1], normal[0]])
    center = point + reference["offset_px"] * normal
    yy, xx = np.mgrid[:rgb.shape[0], :rgb.shape[1]]
    dn = (xx - center[0])*normal[0] + (yy - center[1])*normal[1]
    dt = (xx - center[0])*tangent[0] + (yy - center[1])*tangent[1]
    # Only green texture on both sides of the measured stripe supplies the
    # neutral color and replacement texture. Use the center only for placement.
    rgbf = rgb.astype(np.float32)
    green = rgbf[:, :, 1] - .5*(rgbf[:, :, 0] + rgbf[:, :, 2])
    flanks = (np.abs(dn) >= 12) & (np.abs(dn) <= 24) & (np.abs(dt) <= 28) & (green > 5)
    if not flanks.any():
        raise ValueError("No green donor samples at a measured-high reference patch.")
    grass_rgb = np.median(rgbf[flanks], axis=0)
    half = reference["width_px"]/2 + 4
    alpha = np.clip(half + 1.5 - np.abs(dn), 0, 1)[:, :, None]
    donors = [translated(rgb, normal, s*(half + 14)).astype(np.float32) for s in (-1, 1)]
    # Avoid copying a bright marking/personal obstruction from a donor flank.
    green_weights = [np.clip((v[:, :, 1] - (v[:, :, 0]+v[:, :, 2])/2 - 3)/10, 0, 1)[:, :, None]
                     for v in donors]
    w = green_weights[0] + green_weights[1]
    texture = np.divide(green_weights[0]*donors[0] + green_weights[1]*donors[1], w,
                        out=np.broadcast_to(grass_rgb, rgbf.shape).copy(), where=w > 0)
    erased = np.rint((1-alpha)*rgbf + alpha*texture).astype(np.uint8)
    # A localized neutral disk is a known non-stripe target at the old center.
    disk = np.clip(6.5 - np.hypot(dt, dn), 0, 1)[:, :, None]
    return {
        "original": rgb, "normal_blur_13": motion_blur(rgb, normal),
        "tangent_blur_13": motion_blur(rgb, tangent),
        "contrast_25": np.rint(grass_rgb + .25*(rgbf-grass_rgb)).astype(np.uint8),
        "paint_removed": erased, "white_disk": np.rint((1-disk)*erased + disk*230).astype(np.uint8),
        "normal_shift_3": translated(rgb, normal, 3),
    }


def score(rgb, point, normal, row):
    result = measure(rgb, point, normal)
    continuity = parallel_evidence(rgb, point, normal, result["offset_px"]) if result["status"] == "supported" else 0
    tier, reason = classify(dict(kind=row["kind"], inside_box=False, screen_zone=row["screen_zone"],
                                 raw_nearest_px=float(row["raw_nearest_px"]),
                                 nearest_degrees=float(row["nearest_degrees"] or 0),
                                 continuity=continuity, **result))
    return dict(**result, continuity=continuity, tier=tier, reason=reason)


def choose(rows, count, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for kind in ("straight", "arc"):
        by_frame = defaultdict(list)
        for row in rows:
            if row["kind"] != kind or row["tier"] != "high":
                continue
            x, y = (int(round(float(row[k]))) for k in ("x", "y"))
            if RADIUS <= x < 1920-RADIUS and RADIUS <= y < 1080-RADIUS:
                by_frame[int(row["frame"])].append(row)
        for fid in rng.choice(sorted(by_frame), min(count, len(by_frame)), replace=False):
            candidates = by_frame[fid]
            selected.append(candidates[rng.integers(len(candidates))])
    return selected


def summary(rows):
    answer = []
    for kind in ("all", "straight", "arc"):
        for variant in VARIANTS:
            group = [r for r in rows if r["variant"] == variant and (kind == "all" or r["kind"] == kind)]
            supported = [r for r in group if r["status"] == "supported"]
            differences = [r["center_change_px"] for r in supported]
            result = {
                "kind": kind, "variant": variant, "total": len(group), "supported": len(supported),
                "tiers": dict(Counter(r["tier"] for r in group)),
                "status_counts": dict(Counter(r["status"] for r in group)),
                "median_signed_change_px_on_supported": float(np.median(differences)) if differences else None,
                "median_abs_change_px_on_supported": float(np.median(np.abs(differences))) if differences else None,
                "p90_abs_change_px_on_supported": float(np.percentile(np.abs(differences), 90)) if differences else None,
            }
            if variant == "normal_shift_3" and differences:
                error = np.abs(np.asarray(differences) - 3)
                result["shift_recovery_median_abs_error_px"] = float(np.median(error))
                result["shift_recovery_p90_abs_error_px"] = float(np.percentile(error, 90))
            answer.append(result)
    return answer


def montage(examples, out):
    titles = ["Original", "Normal blur", "Tangent blur", "25% contrast", "Paint removed", "White disk", "+3 px shift"]
    cell = 147
    image = Image.new("RGB", (len(titles)*cell+24, 2*(cell+68)+54), "#171e24")
    draw = ImageDraw.Draw(image)
    fonts = Path("C:/Windows/Fonts")
    font = ImageFont.truetype(str(fonts/"arial.ttf"), 16) if (fonts/"arial.ttf").exists() else ImageFont.load_default()
    for i, title in enumerate(titles):
        draw.text((15+i*cell, 8), title, font=font, fill="white")
    for i, (row, variants, scores) in enumerate(examples):
        top = 32+i*(cell+68)
        draw.text((15, top), f"{row['kind']} | frame {row['frame']} | {row['marking']} | sample {row['sample']}",
                  font=font, fill="#f0c96b")
        for j, variant in enumerate(VARIANTS):
            rgb = variants[variant]
            tile = Image.fromarray(rgb[RADIUS-36:RADIUS+37, RADIUS-36:RADIUS+37]).resize((138,138), Image.Resampling.NEAREST)
            x,y=14+j*cell,top+22
            image.paste(tile, (x,y))
            measured = scores[variant]
            offset = measured["offset_px"] if measured["status"] == "supported" else None
            draw.text((x,y+141), measured["tier"] + (" / %.1fpx" % offset if offset is not None else ""),
                      font=font,fill="white")
    draw.text((15, image.height-27), "Synthetic perturbations applied to real local crops. Offset is signed along the sampled normal.",
              font=font,fill="#c6d2db")
    image.save(out, quality=94, subsampling=0)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--per-kind", type=int, default=32)
    ap.add_argument("--seed", type=int, default=110809)
    args=ap.parse_args()
    root=args.data/"joint_refine_result"/"analysis"
    out=root/"photometric_stress"
    out.mkdir(exist_ok=True,parents=True)
    with (root/"lsd_audit"/"confidence_rows.csv").open(encoding="utf-8") as f:
        selected=choose(list(csv.DictReader(f)),args.per_kind,args.seed)
    results, examples=[],{}
    # The first randomly sampled case of each kind is a fixed illustration;
    # its display does not depend on the outcome of any manipulation.
    for row in selected:
        frame=int(row["frame"])
        image=cv2.imread(str(args.data/"warmup_frames"/f"{frame:05d}.png"))
        point=np.array([float(row["x"]),float(row["y"])])
        normal=np.array([float(row["nx"]),float(row["ny"])])
        x,y=np.rint(point).astype(int)
        rgb=cv2.cvtColor(image[y-RADIUS:y+RADIUS+1,x-RADIUS:x+RADIUS+1],cv2.COLOR_BGR2RGB)
        local=point-[x-RADIUS,y-RADIUS]
        original=score(rgb,local,normal,row)
        if original["tier"] != "high":
            raise RuntimeError(f"Crop failed original high verification for {frame}, {row['sample']}")
        variants=perturbations(rgb,local,normal,original)
        scored={}
        for name, patch in variants.items():
            s=original if name=="original" else score(patch,local,normal,row)
            scored[name]=s
            delta=s["offset_px"]-original["offset_px"] if s["status"]=="supported" else None
            results.append(dict(frame=frame, marking=row["marking"], kind=row["kind"],
                                sample=row["sample"], x=float(row["x"]), y=float(row["y"]),
                                variant=name, center_change_px=delta, **s))
        if row["kind"] not in examples:
            examples[row["kind"]]=(row,variants,scored)
    with (out/"paired_results.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    study=dict(seed=args.seed,points=len(selected),unique_frames=len({r["frame"] for r in selected}),
               sampling="Up to one original high patch per frame per kind; full 145px crop required",
               interpretation="Synthetic controls on originally high patches. Supported describes the local scan;"
               " high/unknown/review are the continuity and geometry gate. Drift is conditional on supported scans."
               " Removed/disk drift is movement of any remaining peak, not localization of true paint.",
               treatment={"blur":"Mean of 13 equally spaced translations spanning -6 to +6 px",
                          "contrast":"0.25 of RGB contrast about median nearby green grass",
                          "removed":"Paint band replaced with green donor texture from both normal flanks",
                          "disk":"Synthetic 12-13 px diameter neutral disk at the original measured center",
                          "shift":"Entire real patch translated +3 px along the fixed normal"},
               summary=summary(results))
    (out/"summary.json").write_text(json.dumps(study,indent=2)+"\n",encoding="utf-8")
    montage([examples["straight"],examples["arc"]],out/"paired_patch_examples.jpg")
    print(f"Wrote {len(selected)} paired patches x {len(VARIANTS)} conditions to {out}")


if __name__ == "__main__":
    main()

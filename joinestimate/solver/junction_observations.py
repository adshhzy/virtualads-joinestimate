"""Install native-image T/L measurements without changing landmark row identities."""
import cv2
import numpy as np

from ..detection.auto_junctions import detect_junctions
from ..geometry.pitch_geometry import global_world


def prepare_auto_junctions(warm, first, stage1, frames, masks, reviewed_corners):
    kw = warm["estimate_kwargs"]
    gb = kw["gb_matching_dict"]
    xy = [p.copy() for p in gb["pts2d"]]
    weights = [w.copy() for w in gb["observation_weights"]]
    normals = [np.zeros_like(p) for p in xy]
    counts = dict(keep=0, intersection=0, normal=0, drop=0)
    audit = {}
    reviewed = {(int(r["frame"]), int(r["key_id"])) for r in reviewed_corners}
    for i, (frame, K, pose, dc) in enumerate(zip(frames, *first[:3], strict=True)):
        fid = frame["index"]
        ids = gb["kpidx"][i]
        world = global_world(gb["pts3d"][i], ids, stage1["width_m"], stage1["length_m"])
        decisions = detect_junctions(cv2.cvtColor(frame["image_bgr"], cv2.COLOR_BGR2RGB), masks[fid],
                                     ids, gb["pts2d"][i], world, (K, pose, dc))
        audit[fid] = entries = []
        for decision in decisions:
            row = decision["row"]
            kid = decision["kid"]
            if ids[row] != kid:
                raise ValueError(f"Frame {fid}: detector landmark {kid} differs from source row {row}")
            if (fid, kid) in reviewed:
                decision = dict(decision, action="keep", reason="reviewed_corner", u=None, v=None,
                                nx=None, ny=None, line="", support={}, evidence={})
            action = decision["action"]
            original = xy[i][row].tolist()
            weight = float(weights[i][row])
            if action in ("normal", "intersection"):
                xy[i][row] = decision["u"], decision["v"]
                if not np.isfinite(xy[i][row]).all():
                    raise ValueError(f"Frame {fid}: non-finite paint measurement for landmark {kid}")
            if action == "normal":
                vector = np.array([decision["nx"], decision["ny"]], dtype=float)
                norm = np.linalg.norm(vector)
                if not np.isclose(norm, 1., rtol=0., atol=1.e-5):
                    raise ValueError(f"Frame {fid}: invalid normal for landmark {kid}")
                normals[i][row] = vector / norm
            if action == "drop":
                weights[i][row] = 0.
            counts[action] += 1
            entries.append(dict(decision, original_uv=original, consensus_weight=weight,
                                stage2_weight=float(weights[i][row])))
    updated = dict(gb, pts2d=xy, observation_weights=weights, image_normals=normals)
    return dict(warm, estimate_kwargs=dict(kw, gb_matching_dict=updated)), dict(counts=counts, frames=audit)

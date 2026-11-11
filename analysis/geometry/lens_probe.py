"""Compare shared radial lens laws on the unchanged V4 52-camera objective."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import cv2
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import brentq, least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse import hstack

from joinestimate.solver.problem import OfflineProblem, nodal_distortion


MODELS = {"linear": (1, False), "quadratic": (2, False), "quartic": (4, False),
          "cubic_k2": (3, True)}


def lens_coordinates(cache, tag):
    degree, use_k2 = MODELS[tag]
    kwargs = cache["estimate_kwargs"]
    prior = kwargs["distort_params_init"][0]
    q = .5 / np.tan(kwargs["camera_params_init"][:, 0] / 2)
    # The incoming warmup law is linear up to round-off. Convert coordinates
    # without changing that physical initializer on any of the 52 frames.
    seed = np.zeros((1 + use_k2, degree + 1))
    n = min(len(prior), degree + 1)
    seed[0, -n:] = prior[-n:]
    np.testing.assert_allclose(np.polyval(seed[0], q), np.polyval(prior, q), atol=1e-12, rtol=0)
    kwargs["distort_params_init"] = seed
    problem = OfflineProblem(cache)
    z0, convert, nodes = nodal_distortion(problem)
    first_node = problem.camera.size + problem.tripod.size
    if use_k2:
        # One shared k2, tied at every node and passed to the OpenCV and circle
        # paths as a strictly constant polynomial with exact zero higher terms.
        end = first_node + len(nodes)
        z0 = np.r_[z0[:end], 0.]
        pattern = hstack([problem.pattern[:, :end], problem.pattern[:, -1:]], format="csr")

        def state(z):
            x = convert(np.r_[z[:end], np.zeros(len(nodes))])
            x[-1] = z[-1]
            return x
    else:
        pattern, state = problem.pattern, convert
    return problem, z0, state, nodes, pattern


def radial_frame(camera, resolution):
    """Check the central monotone inverse branch up to the furthest sensor corner."""
    h, w = resolution
    K = camera["K"]
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    k1, k2 = np.pad(camera["dist_coeffs"], (0, 2-len(camera["dist_coeffs"])))
    max_px = np.hypot(max(cx, w-1-cx), max(cy, h-1-cy))
    rd = max_px / f
    radius = lambda r: r * (1 + r*r * (k1 + k2*r*r))
    critical = np.roots([5*k2, 3*k1, 1.])
    positive = [np.sqrt(root.real) for root in critical if abs(root.imag) < 1e-12 and root.real > 0]
    turn = min(positive, default=np.inf)
    edge_valid = not positive or radius(turn) > rd
    result = dict(frame_id=int(camera["frame_id"]), q=f/h, k1=k1, k2=k2,
                  max_sensor_radius_px=max_px, valid_to_corner=edge_valid,
                  first_stationary_distorted_radius_px=(f*radius(turn) if positive else None))
    if edge_valid:
        hi = turn if positive else max(1., rd)
        while radius(hi) < rd:
            hi *= 2.
        edge = brentq(lambda r: radius(r)-rd, 0., hi)
        # The derivative is quadratic in r². Its minimum on this closed
        # interval is at an endpoint or the quadratic's vertex.
        candidates = [0., edge**2]
        if k2 > 0:
            candidates.append(np.clip(-3*k1/(10*k2), 0., edge**2))
        slope = min(1+3*k1*u+5*k2*u*u for u in candidates)
        result.update(min_slope=slope, undistorted_corner_px=f*edge,
                      corner_displacement_px=max_px-f*edge, k2_corner_displacement_px=f*k2*edge**5)
    # Use radii on the diagonal *inside* the rectangle, and the same OpenCV
    # default five-iteration inverse used by native straight and SIFT residuals.
    corner = np.array([0 if cx >= w-1-cx else w-1, 0 if cy >= h-1-cy else h-1])
    pts = K[:2, 2] + np.linspace(0., 1., 513)[:, None]*(corner-K[:2, 2])
    dist = np.array([k1, k2, 0., 0., 0.])
    rays = cv2.undistortPoints(pts[:, None], K, dist).reshape(-1, 2)
    r = np.linalg.norm(rays, axis=1)
    reproj = K[:2, 2] + rays*(f*(1 + r*r*(k1+k2*r*r)))[:, None]
    result["opencv_roundtrip_max_px"] = float(np.linalg.norm(reproj-pts, axis=1).max())
    return result


def physical_audit(path, frames, resolution):
    rows = [radial_frame(camera, resolution) for camera in frames]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)
    valid = [r for r in rows if r["valid_to_corner"]]
    return dict(frame_count=len(rows),
                missing_corner_inverse_ids=[r["frame_id"] for r in rows if not r["valid_to_corner"]],
                min_forward_slope_valid_frames=min((r["min_slope"] for r in valid), default=None),
                max_opencv_inverse_roundtrip_px=max(r["opencv_roundtrip_max_px"] for r in rows),
                max_abs_corner_displacement_px=max((abs(r["corner_displacement_px"]) for r in valid),default=None),
                max_abs_k2_contribution_corner_px=max((abs(r["k2_corner_displacement_px"]) for r in valid),default=None),
                target=next(r for r in rows if r["frame_id"] == 39934),
                maximum_zoom=max(rows, key=lambda r:r["q"]))


def profile_sensitivity(problem, result, state, nodes, pattern, frames):
    # Reevaluate native residuals by centered differences, taking a large enough
    # absolute step for the historical float32 straight-line image detections.
    z = result.x
    cam_end = problem.camera.size
    lens_start = cam_end + problem.tripod.size
    step = np.r_[np.repeat(1e-5, cam_end), np.full(4, 1e-4), np.maximum(abs(z[lens_start:]), 1.)*1e-4]
    J = approx_derivative(lambda u: problem.residual(state(u)), z, method="3-point",
                          abs_step=step, sparsity=pattern).toarray()
    pose, lens = J[:, :lens_start], J[:, lens_start:]
    coeff, _, rank, _ = lstsq(pose, lens, lapack_driver="gelsy", check_finite=False)
    profiled = lens - pose @ coeff
    _, sv, vh = np.linalg.svd(profiled, full_matrices=False)
    if np.min(sv) <= sv[0] * np.finfo(float).eps * max(profiled.shape):
        raise ArithmeticError("Unidentifiable lens direction")
    norms = np.linalg.norm(profiled, axis=0)
    normalized = profiled / norms
    h = problem.kwargs["resolution"][0]
    q_values = [c["K"][0, 0] / h for c in frames]
    # Sensitivity convention: at a fixed focal and 900 undistorted pixels from
    # the principal point, maximum forward radial displacement among lens
    # variations satisfying ||profiled J * dz|| = 1. This is not a noise CI.
    rows = []
    for c, q in zip(frames, q_values):
        interp = np.linalg.solve(np.vander(nodes).T, np.vander([q], N=len(nodes))[0])
        r = 900./(q*h)
        contrast = 900*r*r*interp
        if len(norms) > len(nodes):
            contrast = np.r_[contrast, 900*r**4]
        rows.append(dict(frame_id=int(c["frame_id"]), q=q,
                         px_per_unit_profiled_residual_norm=float(np.linalg.norm((vh@contrast)/sv))))
    lens_info = dict(pose_rank=int(rank), profiled_singular_values=sv.tolist(),
                     unit_norm_condition=float(np.linalg.cond(normalized)),
                     peak_column_cosine=float(np.max(abs(normalized.T@normalized-np.eye(len(norms))))),
                     max_zoom=max(rows,key=lambda r:r["q"]), target=next(r for r in rows if r["frame_id"]==39934))
    if len(norms) > len(nodes):
        k2_col = profiled[:, -1:]
        extra, _, _, _ = lstsq(profiled[:, :-1], k2_col, lapack_driver="gelsy")
        lens_info["k2_norm_after_pose_and_k1"] = float(np.linalg.norm(k2_col-profiled[:, :-1]@extra))
    return lens_info


def compare_frozen_lens(data, root):
    """Separate a lens-law substitution at identical camera rays from the joint refit."""
    from analysis.geometry.geometry_probe_common import load_cache
    from analysis.lines.straight_projection_errors import ProjectedSegment
    cache = load_cache("full", data=data)
    idx = cache["frame_ids"].index(39934)
    geometry = cache["estimate_kwargs"]["paired_lines_lst"][idx]["Side line bottom"]["3d_line"]
    h = cache["estimate_kwargs"]["resolution"][0]
    with (data/"joint_refine_result_corners_v4/comparison/straight_points.csv").open(encoding="utf-8-sig") as stream:
        sites = [np.array([float(r["x"]),float(r["y"])]) for r in csv.DictReader(stream)
                 if int(r["frame_id"])==39934 and r["group"] in ("manual", "new_station")
                 and r["label"]=="Side line bottom"]
    if len(sites) != 4:
        raise ValueError("Four fixed paint transects required.")
    rows = []
    radial = []
    for condition in ("full", "held"):
        base = root.parent/"control/nominal"/condition
        ref = np.load(base/"refined_frames.npy", allow_pickle=True)
        control = ProjectedSegment(ref[idx], geometry)
        for tag in MODELS:
            fit_dir = root/tag/condition
            if not (fit_dir/"model.json").is_file():
                continue
            meta = json.loads((fit_dir/"model.json").read_text(encoding="utf-8"))
            cams = np.load(fit_dir/"refined_frames.npy", allow_pickle=True)
            poly = np.array(meta["distort_params"])
            for c in ref:
                f = c["K"][0,0]
                q = f/h
                k1, k2 = np.pad([np.polyval(p,q) for p in poly],(0,2-len(poly)))
                r = 900/f
                radial.append(dict(tag=tag,condition=condition,frame_id=int(c["frame_id"]),q=q,
                                   frozen_900px_displacement_delta_px=900*r**2*(k1-c["dist_coeffs"][0]+r**2*k2),
                                   frozen_900px_k2_contribution_px=900*r**4*k2))
            target = ref[idx]
            q = target["K"][0,0]/h
            only = ProjectedSegment(dict(target, dist_coeffs=np.array([np.polyval(p,q) for p in poly])),geometry)
            joint = ProjectedSegment(cams[idx], geometry)
            for p in sites:
                base_hit = control.nearest(p)
                a = base_hit["normal_px"]
                b,c = (m.nearest(p)["normal_px"] for m in (only,joint))
                xyz = control.xyz[0] + base_hit["t"]*(control.xyz[1]-control.xyz[0])
                ray = xyz[:2]/xyz[2]
                normal = np.array([base_hit["nx"],base_hit["ny"]])
                # The closest point's motion along the curve is tangential.
                # At an interior point only the current normal displacement
                # contributes to the first-order signed-distance derivative.
                ds_dk = -float(normal @ ray) * float(ray@ray) * target["K"][0,0]
                if base_hit["endpoint"] or abs(ds_dk)<1e-8:
                    raise ValueError("The fixed-ray linear sensitivity needs an interior regular closest point.")
                rows.append(dict(tag=tag,condition=condition,x=p[0],y=p[1],control_paint_minus_model_px=a,
                                 lens_only_paint_minus_model_px=b,joint_paint_minus_model_px=c,
                                 lens_only_change_px=b-a,joint_change_px=c-a,
                                 frozen_sensitivity_px_per_k1=ds_dk,linearized_delta_k1_to_hit_paint=-a/ds_dk))
    for path, table in ((root/"target_lens_substitution.csv", rows),(root/"frozen_radii.csv", radial)):
        if table:
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=table[0].keys())
                writer.writeheader()
                writer.writerows(table)


def fit(data, out, tag, condition):
    from analysis.geometry.geometry_probe_common import load_cache, write_fit
    cache = load_cache(condition, data=data)
    problem, z0, state, nodes, pattern = lens_coordinates(cache, tag)
    start = time.perf_counter()
    result = least_squares(lambda z: problem.residual(state(z)), z0, method="trf", jac_sparsity=pattern,
                           tr_solver="lsmr", x_scale="jac", max_nfev=100,
                           tr_options=dict(atol=1e-10, btol=1e-10, maxiter=500))
    wall = time.perf_counter() - start
    if not result.success:
        raise RuntimeError(result.message)
    x = state(result.x)
    camera, tripod, distortion, (Ks, Ws, Ds) = problem.cameras_at(x)
    err = problem.residual(x)
    np.testing.assert_allclose(.5*(err @ err), result.cost, rtol=1e-10)
    report = dict(family="lens", tag=tag, model=tag, condition=condition, width_m=68., lens_degree=MODELS[tag][0],
                  shared_constant_k2=MODELS[tag][1], bounds_or_lens_prior=None,
                  heldout_audit=cache["heldout_audit"], tripod_params=tripod.tolist(), nodes=nodes.tolist(),
                  node_values=result.x[problem.camera.size+4:].tolist(), distort_params=distortion.tolist(),
                  cost=float(result.cost), solve_seconds=wall, nfev=result.nfev,
                  termination=result.message, optimality=float(result.optimality), residual_calls=problem.calls,
                  block_costs={name:.5*float(np.sum(err[problem.labels==name]**2)) for name in np.unique(problem.labels)})
    out.mkdir(parents=True,exist_ok=True)
    frames = [dict(frame_id=i,K=k,w2c=w,dist_coeffs=d) for i,k,w,d in zip(problem.frame_ids,Ks,Ws,Ds,strict=True)]
    report["physical_radial_validation"] = physical_audit(out/"radial_validation.csv", frames, problem.kwargs["resolution"])
    report["local_lens_identifiability"] = profile_sensitivity(problem, result, state, nodes, pattern, frames)
    write_fit(out, problem.frame_ids, camera, Ks, Ws, Ds, report)
    np.savez(out/"refined_result.npz", frame_ids=problem.frame_ids, camera_params=camera, tripod_params=tripod,
             distort_params=distortion)
    print(tag, condition, result.cost, round(wall, 2), report["physical_radial_validation"]["min_forward_slope_valid_frames"],
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--condition", choices=("full","held"))
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("D:/work_data/virtualAds_data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--core", type=int)
    args = parser.parse_args()
    if args.core is not None:
        from analysis.lines.boundary_corner_cv import pin
        pin(args.core)
    root = args.out or (args.data/"joint_refine_result_39934_diagnosis/lens")
    if args.summarize:
        compare_frozen_lens(args.data, root)
    elif args.model is not None and args.condition is not None:
        fit(args.data, root/args.model/args.condition, args.model, args.condition)
    else:
        parser.error("Provide both --model and --condition, or --summarize.")

# ruff: noqa: E402
"""Compare shared focal-dependent lens laws with production-equivalent data residuals.

Run using env/lightglue, preferably the solver benchmark's NumPy 2.2.6
overlay. The only output is analysis/zoom_identifiability.json.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.linalg import qr
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from analysis.stages.pixel_objective import Observations


MODELS = ("fixed", "linear", "cubic", "cubic_prior", "cubic_k2", "individual")


def summary(v):
    v = np.asarray(v).ravel()
    if not len(v):
        return {"n": 0}
    a = abs(v)
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "mean_abs": float(a.mean()),
        "median_abs": float(np.median(a)),
        "p95_abs": float(np.quantile(a, 0.95)),
        "max_abs": float(a.max()),
    }


class Zoom(Observations):
    """The standard vectorized model with variable lens order and distortion inversion."""

    def configure(self, model):
        self.model = model
        self.pose_size = 3 * self.n + 4
        self.prior = self.initial[-4:].copy()
        sizes = dict(
            fixed=0, linear=2, cubic=4, cubic_prior=4, cubic_k2=8, individual=self.n
        )
        extra = np.zeros(sizes[model])
        if model not in ("fixed", "individual"):
            n = min(len(extra), 4)
            extra[:n] = self.prior[:n]
        self.x0 = np.r_[self.initial[: self.pose_size], extra]

    def coeffs(self, x, f, ids):
        t = (f / self.h - self.mu) / self.scale
        p = x[self.pose_size :]
        poly = np.polynomial.polynomial.polyval
        k2 = np.zeros_like(f)
        if self.model == "fixed":
            k1 = poly(t, self.prior)
        elif self.model == "individual":
            # Diagnostic only: unconstrained per-frame deviation from the
            # input law at the CURRENT focal. It cannot predict a new frame.
            k1 = poly(t, self.prior) + p[ids]
        else:
            k1 = poly(t, p[:4])
            if self.model == "cubic_k2":
                k2 = poly(t, p[4:])
        return np.column_stack((k1, k2))

    def physical(self, x):
        center, f, _, rot = super().physical(np.r_[x[: self.pose_size], self.prior])
        return center, f, self.coeffs(x, f, np.arange(self.n)), rot

    def image(self, rays, frames, f, k):
        uv = rays[:, :2] / rays[:, 2, None]
        r2 = np.sum(uv**2, axis=1)
        radial = 1 + r2 * (k[frames, 0] + r2 * k[frames, 1])
        return self.principal + uv * (f[frames] * radial)[:, None]

    def bearings(self, pts, frames, f, k):
        normalized = (pts - self.principal) / f[frames, None]
        uv = normalized
        valid = np.ones(len(pts), dtype=bool)
        for _ in range(5):
            r2 = np.sum(uv**2, axis=1)
            radial = 1 + r2 * (k[frames, 0] + r2 * k[frames, 1])
            valid &= radial > 0
            uv = normalized / np.where(valid, radial, 1)[:, None]
        return np.column_stack((uv, np.ones(len(pts))))

    def prior_rows(self, x):
        if self.model != "cubic_prior":
            return np.empty(0)
        # A declared sensitivity experiment, not measured uncertainties.
        # Four anchors to the supplied input lens law, including its extremes.
        q = np.linspace(self.prior_zoom.min(), self.prior_zoom.max(), 4)
        f = q * self.h
        k = self.coeffs(x, f, np.zeros(len(q), dtype=int))[:, 0]
        start = np.polynomial.polynomial.polyval((q - self.mu) / self.scale, self.prior)
        return 4 * 900**3 / f**2 * (k - start)

    def masks(self, train):
        return (
            train[self.global_frame],
            (train[self.pair_i] & train[self.pair_j]),
            train[self.line_frame],
        )

    def fit_residual(self, x, masks):
        mg, ml, ms = masks
        g, a, b, line = self.blocks(x, self.line_xy, False)
        line_weights = np.where(self.circle, 4.0, 2.0)
        return np.r_[
            g[mg].ravel(),
            a[ml].ravel(),
            b[ml].ravel(),
            (line * line_weights)[ms],
            10 * max(abs(x[self.pose_size - 1]) - 1, 0),
            self.prior_rows(x),
        ]

    def sparsity(self, masks):
        mg, ml, ms = masks
        fi = self.pair_i[ml]
        fj = self.pair_j[ml]
        parts = [
            np.repeat(self.global_frame[mg], 2),
            np.repeat(fi, 2),
            np.repeat(fi, 2),
            self.line_frame[ms],
        ]
        ndata = sum(map(len, parts))
        nreg = len(self.prior_rows(self.x0))
        rr, cc = [], []

        def mark(start, frames):
            rows = np.arange(start, start + len(frames))
            for off in range(3):
                rr.extend(rows)
                cc.extend(3 * frames + off)
            if self.model == "individual":
                rr.extend(rows)
                cc.extend(self.pose_size + frames)

        offset = 0
        for i, frames in enumerate(parts):
            mark(offset, frames)
            if i in (1, 2):
                mark(offset, np.repeat(fj, 2))
            offset += len(frames)
        for col in range(
            3 * self.n, len(self.x0) if self.model != "individual" else self.pose_size
        ):
            rr.extend(range(ndata))
            cc.extend([col] * ndata)
        rr.append(ndata)
        cc.append(self.pose_size - 1)
        for col in range(self.pose_size, len(self.x0)):
            rr.extend(range(ndata + 1, ndata + 1 + nreg))
            cc.extend([col] * nreg)
        return coo_matrix(
            (np.ones(len(rr), bool), (rr, cc)), shape=(ndata + 1 + nreg, len(self.x0))
        ).tocsr()


def fit(model, train):
    masks = model.masks(train)
    active = np.r_[
        np.repeat(train, 3), np.ones(len(model.x0) - 3 * model.n, dtype=bool)
    ]

    def expand(v):
        x = model.x0.copy()
        x[active] = v
        return x

    def fn(v):
        return model.fit_residual(expand(v), masks)

    t = perf_counter()
    res = least_squares(
        fn,
        model.x0[active],
        method="trf",
        jac_sparsity=model.sparsity(masks)[:, active],
        x_scale="jac",
        ftol=1e-7,
        gtol=1e-8,
        xtol=1e-8,
        max_nfev=100,
        tr_options={"atol": 1e-8, "btol": 1e-8, "maxiter": 400},
    )
    return expand(res.x), res, perf_counter() - t


def info_after_pose(model, res):
    if len(model.x0) == model.pose_size:
        return {}
    # Project unregularized lens derivatives orthogonally off all nuisance
    # camera/tripod directions. Whitening or covariance would need independent
    # measurement noise; this is a local residual sensitivity diagnostic.
    nprior = len(model.prior_rows(model.x0))
    j = res.jac.toarray()
    if nprior:
        j = j[:-nprior]
    pose, lens = j[:, : model.pose_size], j[:, model.pose_size :]
    basis, tri, piv = qr(pose, mode="economic", pivoting=True, check_finite=False)
    rank = int(
        np.count_nonzero(
            np.abs(np.diag(tri))
            > abs(tri[0, 0]) * max(pose.shape) * np.finfo(float).eps
        )
    )
    projected = lens - basis[:, :rank] @ (basis[:, :rank].T @ lens)
    norms = np.linalg.norm(projected, axis=0)
    sv = np.linalg.svd(projected, compute_uv=False)
    normed = projected / np.maximum(norms, 1e-15)
    sunit = np.linalg.svd(normed, compute_uv=False)
    cos = normed.T @ normed
    return {
        "pose_rank": rank,
        "lens_singular_values": sv.tolist(),
        "lens_column_norms": norms.tolist(),
        "condition_unit_norm_lens": float(sunit[0] / sunit[-1]),
        "max_abs_cross_lens_column_cosine": float(
            np.max(abs(cos - np.eye(len(norms))))
        ),
        "conditioning_definition": "Full-data native loss Jacobian; metric projects out PTZ + tripod. No prior rows.",
    }


def coverage_anchors(model):
    # Pick six spatially spread anchors per frame without using residuals.
    anchor = np.zeros(len(model.world), dtype=bool)
    for i in range(model.n):
        ids = np.flatnonzero(model.global_frame == i)
        pts = model.global_xy[ids]
        chosen = [int(np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))]
        distances = np.full(len(ids), np.inf)
        for _ in range(min(6, len(ids) - 1) - 1):
            distances = np.minimum(
                distances, np.linalg.norm(pts - pts[chosen[-1]], axis=1)
            )
            chosen.append(int(np.argmax(distances)))
        anchor[ids[chosen]] = True
    return anchor


def fit_held_ptz(model, x, held, anchors):
    x = x.copy()
    # Avoid using the warmup camera of a held frame: its initializer may
    # already have incorporated landmarks that are scored as validation.
    train_fovy = np.median(x[: 3 * model.n].reshape(-1, 3)[~held, 0])
    center = x[model.pose_size - 4 : model.pose_size - 1]
    for i in np.flatnonzero(held):
        rows = (model.global_frame == i) & anchors
        rays = model.world[rows] - center
        look = np.mean(rays / np.linalg.norm(rays, axis=1, keepdims=True), axis=0)
        look /= np.linalg.norm(look)
        pan = (np.arctan2(look[0], look[1]) % (2 * np.pi)) - np.pi
        start = np.array([train_fovy, pan, np.arccos(np.clip(look[2], -1, 1))])

        def fun(cam):
            x[3 * i : 3 * i + 3] = cam
            center, f, k, rot = model.physical(x)
            rays = (model.world[rows] - center) @ rot[i].T
            return (
                model.image(rays, model.global_frame[rows], f, k)
                - model.global_xy[rows]
            ).ravel()

        result = least_squares(fun, start, method="lm", max_nfev=80)
        x[3 * i : 3 * i + 3] = result.x
    return x


def diagnostic_probes(model, x, base_f, frame, rho):
    # Use one common reference for comparison across fitted laws. The radius
    # is the undistorted radius inferred from the INPUT camera, not from a
    # candidate. f is the raw camera focal for each corresponding frame.
    k = model.coeffs(x, base_f, np.arange(model.n))
    f = base_f[frame]
    k1, k2 = k[frame].T
    r2 = (rho / f) ** 2
    delta = rho * r2 * (k1 + r2 * k2)
    kprior = np.polynomial.polynomial.polyval(
        (base_f / model.h - model.mu) / model.scale, model.prior
    )
    prior = rho * r2 * kprior[frame]
    radial_slope = 1 + 3 * k1 * r2 + 5 * k2 * r2 * r2
    return {
        "displacement_px": summary(delta),
        "delta_vs_input_prior_px": summary(delta - prior),
        "k2_contribution_px": summary(rho * k2 * r2**2),
        "min_radial_slope_on_observed_radii": float(radial_slope.min()),
        "nonpositive_slope_probes": int(sum(radial_slope <= 0)),
        "sampled_n": len(rho),
    }, delta


def curve_probes(model, x, zoom):
    if model.model == "individual":
        return None
    f = zoom * model.h
    lens = model.coeffs(x, f, np.zeros(len(f), dtype=int))
    r = 900.0
    r2 = (r / f) ** 2
    displacement = r * r2 * (lens[:, 0] + r2 * lens[:, 1])
    slope = 1 + 3 * lens[:, 0] * r2 + 5 * lens[:, 1] * r2**2
    return {
        "zoom_over_H": zoom.tolist(),
        "k1": lens[:, 0].tolist(),
        "k2": lens[:, 1].tolist(),
        "displacement_at_900px": displacement.tolist(),
        "radial_slope_at_900px": slope.tolist(),
    }


def production_data_cost(model, x, saved):
    """Evaluate the same camera/lens state using the original OpenCV residual."""
    from analysis.stages.energy_audit import production_args
    from numpy.polynomial import Polynomial
    import utils

    args = production_args(saved["estimate_kwargs"])
    camera = x[: 3 * model.n].reshape(-1, 3)
    tripod = x[3 * model.n : model.pose_size]
    params = x[model.pose_size :]
    if model.model == "individual":
        _, _, k, _ = model.physical(x)
        camera = np.column_stack((camera, k[:, 0]))
        args.update(
            camera_params_init=camera,
            distort_params_init=None,
            update_distort_params=False,
        )
        packed = np.r_[camera.ravel(), tripod]
    else:
        if model.model == "fixed":
            parts = [model.prior]
        elif model.model == "cubic_k2":
            parts = [params[:4], params[4:]]
        else:
            parts = [params]
        to_native = Polynomial([-model.mu / model.scale, 1 / model.scale])
        coeff = np.stack([Polynomial(p)(to_native).coef[::-1] for p in parts])
        args.update(
            camera_params_init=camera,
            distort_params_init=coeff,
            update_distort_params=True,
        )
        packed = np.r_[camera.ravel(), tripod, coeff.ravel()]
    r = utils.loss_func_offline(packed, **args)
    return float(r @ r / 2)


def render_curves(out, path):
    """Show lens laws and their combined pixel effect at a fixed off-axis pixel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = np.asarray(out["metadata"]["raw_focal_over_H"])
    q = np.linspace(raw.min(), raw.max(), 240)
    t = (q - raw.mean()) / raw.std()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    models = [
        ("fixed", "Input law"),
        ("linear", "Linear k1"),
        ("cubic", "Cubic k1"),
        ("cubic_k2", "Cubic k1 + k2"),
    ]
    for name, label in models:
        if name == "fixed":
            k1 = np.polyval(out["metadata"]["input_linear_descending"], q)
            k2 = np.zeros_like(q)
        else:
            p = out["full"][name]["fitted_lens_parameters_standardized"]
            k1 = np.polynomial.polynomial.polyval(t, p[:4])
            k2 = (
                np.polynomial.polynomial.polyval(t, p[4:])
                if len(p) > 4
                else np.zeros_like(q)
            )
        if name != "cubic_k2":
            left.plot(q, k1, label=label)
        r = 900 / (1080 * q)
        right.plot(q, 900 * (k1 * r**2 + k2 * r**4), label=label)
    left.scatter(
        raw,
        out["metadata"]["raw_k1"],
        c="black",
        s=9,
        alpha=0.45,
        label="52 input frames",
    )
    left.set_ylabel("Radial coefficient k1")
    right.set_ylabel("Predicted radial shift (px)")
    left.set_title("Per-frame value of a shared curve")
    right.set_title("At 900 px from the principal point")
    for ax in (left, right):
        ax.set_xlabel("Focal length / image height")
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("D:/work_data/virtualAds_data")
    )
    opts = parser.parse_args()
    root = opts.data / "joint_refine_result/analysis"
    saved = np.load(root / "solver_benchmark/problem.npy", allow_pickle=True).item()
    n = len(saved["frame_ids"])
    ids = np.asarray(saved["frame_ids"])
    m = Zoom(saved, root / "lsd_audit/stripe_profiles.csv", 20261108)
    rows = [
        np.load(p, allow_pickle=True).item()
        for p in sorted((opts.data / "warmup_frames_dir").glob("*.npy"))
    ]
    if list(ids) != [rec["index"] for rec in rows]:
        raise ValueError("Data and cache frame orders differ")
    base_f = np.array([r["K"][0, 0] for r in rows])
    zoom = base_f / m.h
    m.prior_zoom = zoom
    k_input = np.array([r["dist_coeffs"][0] for r in rows])
    coef = np.polyfit(zoom, k_input, 1)
    deviation = k_input - np.polyval(coef, zoom)
    # Unique observed pixels (deduplicate across local edges); infer reference
    # undistorted radius using the INPUT k1 curve and measured raw focal.
    raw_frame = np.r_[m.global_frame, m.pair_i, m.pair_j, m.line_frame]
    raw_xy = np.vstack((m.global_xy, m.xy0, m.xy1, m.line_xy))
    used = np.unique(np.column_stack((raw_frame, raw_xy)), axis=0)
    pf = used[:, 0].astype(int)
    pr = np.linalg.norm(used[:, 1:] - m.principal, axis=1)
    rho = pr.copy()
    for _ in range(8):
        rho = pr / (1 + k_input[pf] * (rho / base_f[pf]) ** 2)
    order = np.argsort(zoom)
    extreme = 8
    held_sets = {
        "low": order[:extreme],
        "middle": order[n // 2 - extreme // 2 : n // 2 + extreme // 2],
        "high": order[-extreme:],
    }
    anchors = coverage_anchors(m)
    all_frames = np.ones(n, dtype=bool)
    out = {
        "numpy_version": np.__version__,
        "fold_definition": "8 lowest / middle / highest frames by "
        "input f/H; all their observations excluded from fitting shared lens/tripod. Each unseen frame "
        "then fits only its three PTZ variables using six spatially spread global landmarks. Its starting "
        "fovy is the TRAIN median; starting orientation is derived from the TRAIN center and six held anchor "
        "world positions. No held warmup K or pose is used in this step; remaining "
        "global anchors, touching local edges and all its frozen white lines are validation.",
        "measurement_geometry": "All calibration uses fixed original measurements, actual 2D global and "
        "bidirectional local reprojection, signed 2/4 times straight/circle ground residual, original "
        "roll hinge. No held-frame lens parameters. Per-frame k values always evaluated at CURRENT "
        "focal/height. Candidate-independent probe radii use raw undistorted rays and raw focal to "
        "compare optical distortion at identical zoom/radius; they are not independent observations.",
        "models": {
            "fixed": "Measured metadata prior evaluated at the current focal",
            "linear": "Shared k1 degree 1",
            "cubic": "Shared k1 degree 3",
            "cubic_prior": "Cubic plus 4 pseudo-observations to input prior at "
            "uniform raw zoom bounds, at radius 900px, weight 4 residual units / prior-pixel deviation",
            "cubic_k2": "Separate shared k1 and k2 cubics, eight coefficients; k2 initialized at zero",
            "individual": "Full-data diagnostic: independent additive correction per frame to input k1 law; no predictive new-frame law",
        },
        "metadata": {
            "n": n,
            "raw_focal_over_H": zoom.tolist(),
            "raw_k1": k_input.tolist(),
            "frame_ids": ids.tolist(),
            "input_linear_descending": coef.tolist(),
            "deviation_from_line": summary(deviation),
            "probe_radii_px": summary(rho),
            "probe_r_over_f": summary(rho / base_f[pf]),
            "pixels_per_unit_k1_at_probes": summary(rho * (rho / base_f[pf]) ** 2),
            "pixels_per_unit_k2_at_probes": summary(rho * (rho / base_f[pf]) ** 4),
        },
        "full": {},
        "zoom_holdout": {},
    }
    full_disp = {}

    def run(model_name, held=None):
        m.configure(model_name)
        train = all_frames if held is None else ~held
        x, res, wall = fit(m, train)
        if held is not None:
            x = fit_held_ptz(m, x, held, anchors)
        _, f, k, _ = m.physical(x)
        g, a, b, _ = m.blocks(x, m.line_xy, False)
        mask = all_frames if held is None else held
        q = f / m.h
        gmask = mask[m.global_frame]
        if held is not None:
            gmask = gmask & ~anchors
        lmask = mask[m.pair_i] | mask[m.pair_j]
        linemask = mask[m.line_frame]
        _, _, _, linepx = m.blocks(x, m.line_xy, True)
        probe_mask = mask[pf]
        probes, displacement = diagnostic_probes(
            m, x, base_f, pf[probe_mask], rho[probe_mask]
        )
        d = {
            "fit_sec": wall,
            "status": int(res.status),
            "nfev": res.nfev,
            "optimality": float(res.optimality),
            "objective_cost": float(res.cost),
            "data_only_cost": float(
                res.cost - 0.5 * (m.prior_rows(x) @ m.prior_rows(x))
            ),
            "current_train_zoom_range": [float(q[train].min()), float(q[train].max())],
            "current_evaluated_zoom_range": [
                float(q[mask].min()),
                float(q[mask].max()),
            ],
            "n_evaluated_outside_current_train_zoom": int(
                sum((q[mask] < q[train].min()) | (q[mask] > q[train].max()))
            ),
            "global_validation_px": summary(np.linalg.norm(g[gmask], axis=1)),
            "local_validation_bidir_px": summary(
                np.linalg.norm(np.vstack((a[lmask], b[lmask])), axis=1)
            ),
            "straight_validation_normal_px": summary(linepx[linemask & ~m.circle]),
            "arc_validation_normal_px": summary(linepx[linemask & m.circle]),
            "tripod_params": x[m.pose_size - 4 : m.pose_size].tolist(),
            "fitted_lens_parameters_standardized": x[m.pose_size :].tolist(),
            "final_frame_focal_over_H": q.tolist(),
            "final_frame_k1_k2": k.tolist(),
            "physical_probes_raw_reference": probes,
            "curve_evaluation_only_not_ground_truth": curve_probes(
                m, x, np.array([2.5, 3.0, 3.5, 5.0, 6.5, 7.5, 9.0])
            ),
        }
        if held is None:
            d["conditional_information"] = info_after_pose(m, res)
            d["original_production_data_cost"] = production_data_cost(m, x, saved)
            full_disp[model_name] = displacement
        else:
            d["pose_conditioning_anchors_px"] = summary(
                np.linalg.norm(g[mask[m.global_frame] & anchors], axis=1)
            )
            d["held_frame_ids"] = ids[mask].tolist()
            d["held_frame_validation"] = []
            for i in np.flatnonzero(mask):
                gi = gmask & (m.global_frame == i)
                pairs = (m.pair_i == i) | (m.pair_j == i)
                d["held_frame_validation"].append(
                    {
                        "id": int(ids[i]),
                        "raw_zoom": float(zoom[i]),
                        "fitted_zoom": float(q[i]),
                        "outside_fitted_train_zoom": bool(
                            q[i] < q[train].min() or q[i] > q[train].max()
                        ),
                        "held_global_px": summary(np.linalg.norm(g[gi], axis=1)),
                        "incident_local_px": summary(
                            np.linalg.norm(np.vstack((a[pairs], b[pairs])), axis=1)
                        ),
                    }
                )
        print(
            model_name,
            "full" if held is None else "hold",
            round(res.cost, 2),
            round(d["global_validation_px"]["mean"], 3),
            round(d["local_validation_bidir_px"]["mean"], 3),
            flush=True,
        )
        return d

    for model in MODELS:
        out["full"][model] = run(model)
    out["full_probe_delta_vs_linear_px"] = {
        k: summary(v - full_disp["linear"]) for k, v in full_disp.items()
    }
    for label, ix in held_sets.items():
        mask = np.zeros(n, dtype=bool)
        mask[ix] = True
        out["zoom_holdout"][label] = {
            model: run(model, mask) for model in MODELS if model != "individual"
        }
    path = root / "zoom_identifiability.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf8")
    render_curves(out, root / "zoom_curves.png")
    print(path, flush=True)


if __name__ == "__main__":
    main()

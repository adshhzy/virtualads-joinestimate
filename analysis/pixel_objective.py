"""Ablate ground- vs image-domain residuals on the shared-center, k1-only dataset.

Requires the solver benchmark cache and LSD audit CSV. Fits experimental
parameters only; production estimates are never overwritten. Distances in the
image are first-order normal distances, including radial distortion.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix


def rotate(matrices, vectors):
    return np.einsum("nij,nj->ni", matrices, vectors)


class Observations:
    def __init__(self, saved, profiles, seed):
        args = saved["estimate_kwargs"]
        cams = args["camera_params_init"]
        self.n = len(cams)
        self.h, self.w = args["resolution"]
        self.principal = np.array([self.w, self.h]) / 2
        focal_unit = 0.5 / np.tan(cams[:, 0] / 2)
        self.mu, self.scale = focal_unit.mean(), focal_unit.std()
        k1 = Polynomial(args["distort_params_init"][0, ::-1])
        scaled = k1(Polynomial([self.mu, self.scale])).coef
        self.initial = np.r_[cams.ravel(), args["tripod_params_init"], scaled]
        rng = np.random.default_rng(seed)
        gb = args["gb_matching_dict"]
        self.world, self.global_xy = [
            np.concatenate(gb[key]) for key in ("pts3d", "pts2d")
        ]
        self.global_frame = np.repeat(np.arange(self.n), [len(p) for p in gb["pts3d"]])
        self.global_test = np.zeros(len(self.world), dtype=bool)
        for i in range(self.n):
            rows = np.flatnonzero(self.global_frame == i)
            self.global_test[
                rng.choice(rows, max(1, len(rows) // 5), replace=False)
            ] = True

        edges = args["loc_matching_dict"]
        edge_ids = list(edges)
        sizes = [len(edges[ij][0]) for ij in edge_ids]
        self.pair_i, self.pair_j = np.repeat(edge_ids, sizes, axis=0).T
        self.xy0, self.xy1 = [
            np.concatenate([edges[ij][side] for ij in edge_ids]) for side in (0, 1)
        ]
        self.edge_factor = np.sqrt(np.minimum(1.0, 24 / np.repeat(sizes, sizes)))
        self.local_test = np.repeat(
            rng.permutation(len(sizes)) < len(sizes) // 5, sizes
        )

        with profiles.open(encoding="utf-8-sig", newline="") as f:
            profile = {
                (int(r["frame"]), r["marking"], int(r["sample"])): r
                for r in csv.DictReader(f)
            }
        rows = []
        for i, marks in enumerate(args["paired_lines_lst"]):
            for mark, obj in marks.items():
                pts = obj["2d_pts"]
                circle = "circle" in mark
                if circle:
                    center, radius = obj["3d_circle"]
                    center = np.asarray(center)[:2]
                    normal = np.zeros(2)
                else:
                    start, end = np.asarray(obj["3d_line"])[:, :2]
                    direction = (end - start) / np.linalg.norm(end - start)
                    normal = np.array([-direction[1], direction[0]])
                    center, radius = start, 0.0
                for j, pt in enumerate(pts):
                    p = profile[saved["frame_ids"][i], mark, j]
                    if not np.allclose(pt, [float(p["x"]), float(p["y"])], atol=1e-3):
                        raise ValueError("LSD audit and cached observations disagree")
                    ok = p["status"] == "supported"
                    offset = float(p["offset_px"]) if ok else 0.0
                    adjusted = pt + offset * np.array([float(p["nx"]), float(p["ny"])])
                    rows.append((i, mark, pt, adjusted, ok, center, normal, radius))
        self.line_frame = np.array([r[0] for r in rows])
        (
            self.line_xy,
            self.adjusted,
            self.support,
            self.origin,
            self.normal,
            self.radius,
        ) = [np.asarray([r[k] for r in rows]) for k in (2, 3, 4, 5, 6, 7)]
        self.circle = self.radius > 0
        groups = np.unique([(r[0], r[1]) for r in rows], axis=0, return_inverse=True)[
            1
        ].ravel()
        group_test = rng.permutation(groups.max() + 1) < (groups.max() + 1) // 5
        self.line_test = group_test[groups]
        self.group = groups

    def physical(self, x):
        camera = x[: 3 * self.n].reshape(-1, 3)
        center = x[-8:-5]
        f = 0.5 * self.h / np.tan(camera[:, 0] / 2)
        k = np.polynomial.polynomial.polyval(
            (f / self.h - self.mu) / self.scale, x[-4:]
        )
        sn, cs = np.sin(camera[:, 1] + np.pi), np.cos(camera[:, 1] + np.pi)
        se, ce = np.sin(camera[:, 2]), np.cos(camera[:, 2])
        look = np.column_stack((se * sn, se * cs, ce))
        up = np.column_stack((ce * sn, ce * cs, -se))
        right = np.cross(look, up)
        a = np.radians(x[-5])
        rot = np.stack(
            (
                np.cos(a) * right + np.sin(a) * up,
                np.sin(a) * right - np.cos(a) * up,
                look,
            ),
            axis=1,
        )
        return center, f, k, rot

    def image(self, rays, frames, f, k):
        xy = rays[:, :2] / rays[:, 2:3]
        return (
            self.principal
            + xy * (f[frames] * (1 + k[frames] * np.sum(xy * xy, axis=1)))[:, None]
        )

    def bearings(self, pts, frames, f, k):
        normalized = (pts - self.principal) / f[frames, None]
        xy = normalized
        for _ in range(
            5
        ):  # OpenCV undistortPoints default for the one-coefficient lens.
            xy = normalized / (
                1 + k[frames, None] * np.sum(xy * xy, axis=1, keepdims=True)
            )
        return np.column_stack((xy, np.ones(len(pts))))

    def ground_error(self, xy, center, f, k, rot):
        frame = self.line_frame
        rays = rotate(rot[frame].transpose(0, 2, 1), self.bearings(xy, frame, f, k))
        ground = center[:2] - center[2] * rays[:, :2] / rays[:, 2:3]
        delta = ground - self.origin
        return np.where(
            self.circle,
            np.linalg.norm(delta, axis=1) - self.radius,
            np.sum(delta * self.normal, axis=1),
        )

    def blocks(self, x, xy, pixel):
        center, f, k, rot = self.physical(x)
        gf = self.global_frame
        global_error = (
            self.image(rotate(rot[gf], self.world - center), gf, f, k) - self.global_xy
        )

        def transfer(source, target, a, b):
            rel = rot[b] @ rot[a].transpose(0, 2, 1)
            return (
                self.image(rotate(rel, self.bearings(source, a, f, k)), b, f, k)
                - target
            )

        i, j = self.pair_i, self.pair_j
        local0 = transfer(self.xy0, self.xy1, i, j)
        local1 = transfer(self.xy1, self.xy0, j, i)

        def ground(q):
            return self.ground_error(q, center, f, k, rot)

        line = ground(xy)
        if pixel:
            dx = ground(xy + [0.5, 0]) - ground(xy - [0.5, 0])
            dy = ground(xy + [0, 0.5]) - ground(xy - [0, 0.5])
            line = line / np.maximum(np.hypot(dx, dy), 1e-6)
        return global_error, local0, local1, line

    def sets(self, variant):
        use_lines = ~self.line_test
        if variant == "pixel_confirmed":
            use_lines = use_lines & self.support
        if variant == "straight_hybrid":
            use_lines = use_lines & (self.support | self.circle)
        return ~self.global_test, ~self.local_test, use_lines

    def residual(self, x, variant):
        mg, ml, ms = self.sets(variant)
        pixel = variant != "legacy"
        xy = self.adjusted if variant == "pixel_confirmed" else self.line_xy
        if variant == "straight_hybrid":
            xy = np.where(self.circle[:, None], self.line_xy, self.adjusted)
        g, a, b, line = self.blocks(x, xy, pixel)
        if pixel:
            # Vector soft-L1 on pixel norms, preserving direction. The 24 and
            # 3 caps bound influence of many correlated points on one edge/mark.
            def robust(vec):
                squared = np.sum(vec * vec, axis=1)
                return vec * np.sqrt(2 / (np.sqrt(1 + squared) + 1))[:, None]

            counts = np.bincount(self.group[ms], minlength=self.group.max() + 1)
            factor = np.sqrt(np.minimum(1.0, 3 / np.maximum(counts[self.group], 1)))
            if variant == "straight_hybrid":
                ground = self.ground_error(xy, *self.physical(x))
                line = np.where(
                    self.circle,
                    4 * ground,
                    3 * robust((line / 3)[:, None])[:, 0] * factor,
                )
            else:
                g = robust(g / 6)
                a = robust(a / 2) * self.edge_factor[:, None] / np.sqrt(2)
                b = robust(b / 2) * self.edge_factor[:, None] / np.sqrt(2)
                line = (
                    robust((line / np.where(self.circle, 3.0, 2.0))[:, None])[:, 0]
                    * factor
                )
        else:
            line = line * np.where(self.circle, 4.0, 2.0)
        return np.r_[
            g[mg].ravel(),
            a[ml].ravel(),
            b[ml].ravel(),
            line[ms],
            10 * max(abs(x[-5]) - 1, 0),
        ]

    def pattern(self, variant):
        mg, ml, ms = self.sets(variant)
        n_g = 2 * sum(mg)
        n_edge = 2 * sum(ml)
        n_line = sum(ms)
        n = n_g + 2 * n_edge + n_line + 1
        rr, cc = [], []

        def mark(start, frames):
            rows = np.arange(len(frames)) + start
            for off in range(3):
                rr.extend(rows)
                cc.extend(3 * frames + off)

        mark(0, np.repeat(self.global_frame[mg], 2))
        for start in (n_g, n_g + n_edge):
            for fs in (self.pair_i, self.pair_j):
                mark(start, np.repeat(fs[ml], 2))
        mark(n_g + 2 * n_edge, self.line_frame[ms])
        for col in range(3 * self.n, len(self.initial)):
            rr.extend(range(n - 1))
            cc.extend([col] * (n - 1))
        rr.append(n - 1)
        cc.append(len(self.initial) - 5)
        return coo_matrix(
            (np.ones(len(rr), bool), (rr, cc)), shape=(n, len(self.initial))
        ).tocsr()

    def validate(self, x):
        g, a, b, line = self.blocks(x, self.adjusted, True)

        def metrics(v):
            return dict(
                n=len(v),
                mean=float(np.mean(abs(v))),
                median=float(np.median(abs(v))),
                p90=float(np.percentile(abs(v), 90)),
            )

        held = self.line_test & self.support
        return dict(
            global_px=metrics(np.linalg.norm(g[self.global_test], axis=1)),
            local_px=metrics(
                np.linalg.norm(
                    np.concatenate((a[self.local_test], b[self.local_test])), axis=1
                )
            ),
            straight_px=metrics(line[held & ~self.circle]),
            arc_px=metrics(line[held & self.circle]),
        )

    def full_reference(self, data, saved):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from utils import loss_func_offline

        args = saved["estimate_kwargs"]
        z = np.load(data / "joint_refine_result/refined_result.npz")
        result = {}
        for key, cam, tripod, k1 in (
            (
                "initial",
                args["camera_params_init"],
                args["tripod_params_init"],
                args["distort_params_init"],
            ),
            ("production", z["camera_params"], z["tripod_params"], z["distort_params"]),
        ):
            ref = loss_func_offline(
                np.r_[cam.ravel(), tripod, k1.ravel()],
                args["gb_matching_dict"],
                args["loc_matching_dict"],
                args["resolution"],
                args["camera_params_init"],
                args["tripod_params_init"],
                args["distort_params_init"],
                True,
                True,
                True,
                False,
                0.5,
                1.0,
                args["paired_lines_lst"],
                0.25,
            )
            transformed = Polynomial(k1[0, ::-1])(
                Polynomial([self.mu, self.scale])
            ).coef
            fast = self.residual(np.r_[cam.ravel(), tripod, transformed], "legacy")
            # Blocks are permuted; the ground-line distance now has a sign.
            difference = np.max(abs(np.sort(abs(ref)) - np.sort(abs(fast))))
            if difference > 1e-3:
                raise ValueError(f"Baseline residual differs: {difference}")
            result[key] = dict(
                cost=float(ref @ ref / 2),
                fast_cost=float(fast @ fast / 2),
                max_abs_magnitude_diff=float(difference),
            )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("D:/work_data/virtualAds_data")
    )
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Benchmark the equivalent vectorized objective on all production data.",
    )
    opts = parser.parse_args()
    root = opts.data / "joint_refine_result/analysis"
    saved = np.load(root / "solver_benchmark/problem.npy", allow_pickle=True).item()
    obs = Observations(saved, root / "lsd_audit/stripe_profiles.csv", opts.seed)
    out = root / "pixel_objective"
    out.mkdir(exist_ok=True)
    if opts.full:
        for mask in (obs.global_test, obs.line_test, obs.local_test):
            mask[:] = False
        summary = dict(equivalence=obs.full_reference(opts.data, saved), runs={})
    else:
        summary = dict(
            seed=opts.seed, initial_holdout=obs.validate(obs.initial), runs={}
        )
    for variant in (
        ("legacy",)
        if opts.full
        else ("legacy", "pixel_all", "pixel_confirmed", "straight_hybrid")
    ):
        pattern = obs.pattern(variant)
        calls = 0

        def fun(x):
            nonlocal calls
            calls += 1
            return obs.residual(x, variant)

        # Establish cost/geometry equivalence before comparing models.
        t = time.perf_counter()
        res = least_squares(
            fun,
            obs.initial,
            method="trf",
            jac_sparsity=pattern,
            x_scale="jac",
            ftol=1e-7,
            xtol=1e-8,
            gtol=1e-8,
            max_nfev=80,
            tr_options={"atol": 1e-8, "btol": 1e-8, "maxiter": 400},
        )
        wall = time.perf_counter() - t
        if opts.full:
            g, a, b, m = obs.blocks(res.x, obs.line_xy, False)
            vals = dict(
                global_px_mean=float(np.linalg.norm(g, axis=1).mean()),
                local_px_mean=float(np.linalg.norm(np.vstack((a, b)), axis=1).mean()),
                straight_m_rms=float(np.sqrt(np.mean(m[~obs.circle] ** 2))),
                arc_m_rms=float(np.sqrt(np.mean(m[obs.circle] ** 2))),
            )
        else:
            vals = obs.validate(res.x)
        summary["runs"][variant] = dict(
            sec=wall,
            nfev=res.nfev,
            callback_calls=calls,
            status=res.status,
            termination=res.message,
            cost=res.cost,
            optimality=res.optimality,
            **({"full_fit": vals} if opts.full else {"holdout": vals}),
            tripod=res.x[-8:-4].tolist(),
        )
        tag = "full" if opts.full else str(opts.seed)
        np.save(out / f"{variant}_{tag}.npy", res.x)
        (out / f"scores_{tag}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(variant, round(wall, 2), res.nfev, res.message, vals, flush=True)


if __name__ == "__main__":
    main()

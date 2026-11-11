"""Factorial check: lens curve complexity versus local paint evidence.

Uses the established held-marking and held-edge splits from pixel_objective.py.
All models recompute each frame's k1 from that frame's CURRENT focal length.
Neither a source-frame k1 nor a pooled constant is substituted during fitting.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from analysis.stages.pixel_objective import Observations, least_squares, np


class ConfidenceProblem(Observations):
    def __init__(self, saved, profiles, tiers, temporal, seed):
        super().__init__(saved, profiles, seed)
        with tiers.open(encoding="utf-8-sig", newline="") as f:
            rows = {
                (int(r["frame"]), r["marking"], int(r["sample"])): r
                for r in csv.DictReader(f)
            }
        neighbors = defaultdict(list)
        with temporal.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["status"] == "supported":
                    key = (int(row["frame"]), row["mark"], int(row["sample"]))
                    neighbors[key].append(
                        (int(row["lag"]), float(row["mapped_offset"]))
                    )
        levels = []
        admitted = []
        for i, markings in enumerate(saved["estimate_kwargs"]["paired_lines_lst"]):
            for name, data in markings.items():
                for j in range(len(data["2d_pts"])):
                    key = (saved["frame_ids"][i], name, j)
                    row = rows[key]
                    levels.append(row["tier"])
                    clean = (
                        row["inside_box"] == "False"
                        and row["screen_zone"] == "other"
                        and row["status"] == "supported"
                        and float(row["raw_nearest_px"]) <= 24
                    )
                    if "circle" in name:
                        clean = clean and float(row["nearest_degrees"]) <= 10
                    if clean:
                        offset = float(row["offset_px"])
                        votes = [
                            lag
                            for lag, shift in neighbors[key]
                            if abs(shift - offset) <= 2.5
                        ]
                        clean = (
                            abs(offset) <= 8
                            and any(lag < 0 for lag in votes)
                            and any(lag > 0 for lag in votes)
                        )
                    admitted.append(row["tier"] == "high" or clean)
        self.tiers = np.asarray(levels)
        self.admitted = np.asarray(admitted)

    def sets(self, variant):
        global_mask, local_mask, line_mask = super().sets("legacy")
        if variant == "evidence":
            line_mask = (
                line_mask & np.isin(self.tiers, ["high", "review"]) & self.support
            )
        if variant == "corroborated":
            line_mask = line_mask & self.admitted
        return global_mask, local_mask, line_mask

    def residual(self, x, variant):
        if variant == "legacy":
            return super().residual(x, "legacy")
        gmask, lmask, smask = self.sets(variant)
        g, a, b, d = self.blocks(x, self.adjusted, True)
        # One exploratory scale schedule. Ambiguous samples contribute no line residual.
        high = self.tiers == "high"
        sigma = np.where(
            self.circle, np.where(high, 3.0, 6.0), np.where(high, 1.5, 4.0)
        )
        whitened = d / sigma
        smooth = whitened * np.sqrt(2 / (1 + np.sqrt(1 + whitened**2)))
        n = np.bincount(self.group[smask], minlength=self.group.max() + 1)[self.group]
        scale = 2 * np.sqrt(np.minimum(1.0, 3 / np.maximum(n, 1)))
        return np.r_[
            g[gmask].ravel(),
            a[lmask].ravel(),
            b[lmask].ravel(),
            (scale * smooth)[smask],
            10 * max(abs(x[-5]) - 1, 0),
        ]

    def fit(self, variant, degree):
        x0 = self.initial.copy()
        active = np.ones(len(x0), bool)
        if degree == 1:
            x0[-2:] = 0
            active[-2:] = False

        def unpack(v):
            x = x0.copy()
            x[active] = v
            return x

        calls = 0

        def fun(v):
            nonlocal calls
            calls += 1
            return self.residual(unpack(v), variant)

        start = perf_counter()
        fit = least_squares(
            fun,
            x0[active],
            jac_sparsity=self.pattern(variant)[:, active],
            x_scale="jac",
            ftol=1e-7,
            xtol=1e-8,
            gtol=1e-8,
            max_nfev=80,
            tr_options={"atol": 1e-8, "btol": 1e-8, "maxiter": 400},
        )
        elapsed = perf_counter() - start
        x = unpack(fit.x)
        return dict(
            solve_s=elapsed,
            termination=fit.message,
            status=fit.status,
            calls=calls,
            scores=self.validate(x),
            tripod=x[-8:-4].tolist(),
            lens_coeffs_centered_ascending=x[-4:].tolist(),
            q_center=self.mu,
            q_scale=self.scale,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("D:/work_data/virtualAds_data")
    )
    args = parser.parse_args()
    root = args.data / "joint_refine_result/analysis"
    saved = np.load(root / "solver_benchmark/problem.npy", allow_pickle=True).item()
    out = root / "shared_curve_confidence"
    out.mkdir(exist_ok=True)
    reports = {}
    for seed in [20261108, 20261109, 20261110, 20261111, 20261112]:
        model = ConfidenceProblem(
            saved,
            root / "lsd_audit/stripe_profiles.csv",
            root / "lsd_audit/confidence_rows.csv",
            root / "temporal_visibility/neighbor_profiles.csv",
            seed,
        )
        reports[seed] = {}
        for variant in ["legacy", "evidence", "corroborated"]:
            for degree in [1, 3]:
                k = f"{variant}_degree{degree}"
                reports[seed][k] = model.fit(variant, degree)
                print(seed, k, round(reports[seed][k]["solve_s"], 2), flush=True)
        (out / "held_results.json").write_text(
            json.dumps(reports, indent=2), encoding="utf-8"
        )
    summary = {}
    for key in next(iter(reports.values())):
        runs = [row[key] for row in reports.values()]
        summary[key] = {
            metric: mean(run["scores"][metric]["mean"] for run in runs)
            for metric in runs[0]["scores"]
        }
        summary[key]["all_converged"] = all(run["status"] > 0 for run in runs)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

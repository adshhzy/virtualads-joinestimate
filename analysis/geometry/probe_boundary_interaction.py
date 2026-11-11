"""Cross the field-width test with the checkpoint, or change just one touchline for diagnosis."""
import argparse

import numpy as np
from analysis.geometry.geometry_probe_common import DATA, DEST, load_cache, solve_cache
from analysis.geometry.pitch_width_probe import apply_width


def fit(width, condition, mode):
    cache = load_cache(condition)
    kw = cache["estimate_kwargs"]
    evidence = apply_width(cache, width)
    # Widths are rescored using both explicit boundaries. Inner template, center circle
    # and boxes remain identical. These asymmetric variants are only reference tests.
    half_near = width / 2
    half_far = -width / 2
    if mode in ("near_only", "translate"):
        half_far = -34. if mode == "near_only" else half_near - 68.
    if mode == "far_only":
        half_near = 34.
    if mode not in ("checkpoint",):
        def adjust(points):
            initial = points[:, 1].copy()
            points[np.isclose(initial, width/2), 1] = half_near
            points[np.isclose(initial, -width/2), 1] = half_far
        for world in kw["gb_matching_dict"]["pts3d"]:
            adjust(world)
        for marks in kw["paired_lines_lst"]:
            for m in marks.values():
                adjust(m["3d_line"])
    fixed = []
    if mode == "checkpoint":
        np.testing.assert_array_equal(kw["tripod_params_init"], np.load(DATA/"tripod_params_checkpoint2.npy"))
        start = kw["camera_params_init"].size
        fixed = range(start, start+4)
    tag = f"{mode}_{width:g}"
    return solve_cache(cache, DEST/"combined"/tag/condition,
                       dict(family="combined", tag=tag, width_m=half_near-half_far,
                            near_y=half_near, far_y=half_far, starting_width=width,
                            condition=condition, mode=mode, geometry_counts=evidence), fixed_columns=fixed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition", choices=("full", "held"))
    p.add_argument("mode", choices=("checkpoint", "near_only", "far_only", "translate"))
    p.add_argument("width", type=float)
    a = p.parse_args()
    r = fit(a.width, a.condition, a.mode)
    print(r["tag"], r["condition"], r["cost"])

"""Exercise both vendoring layouts from a clean interpreter owned by the host."""
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np


REPO = Path(__file__).resolve().parents[2]
HOST_MODULES = ("calibration_api", "utils", "soccer_lsd", "joinestimate", "joint_refine_estimate",
                "match_frames", "match_spatial_frames", "pitch_result", "viz_compare_frames")

# This file runs as the host entrypoint, including in detector workers started using spawn.
HOST_CLIENT = """\
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import json
import pickle
import sys

def main():
    mode, *host_names = sys.argv[1:]
    host_modules = {name: import_module(name) for name in host_names}
    original_path = list(sys.path)
    assert Path.cwd() != Path(__file__).resolve().parent
    from broadcast.video.renamed_ptz import calibrate_keyframes, match_keyframes, ResultPitch
    from broadcast.video.renamed_ptz import calibration_api
    assert calibrate_keyframes is calibration_api.calibrate_keyframes
    assert match_keyframes is calibration_api.match_keyframes
    assert calibrate_keyframes.__module__.startswith("broadcast.video.renamed_ptz.")
    assert ResultPitch.__module__.startswith("broadcast.video.renamed_ptz.")
    assert not any(name.startswith("analysis.") for name in sys.modules)
    assert "lightglue" not in sys.modules

    with Path(__file__).with_name("inputs.pickle").open("rb") as stream:
        frames, tripod, known_edge = pickle.load(stream)
    edges = [known_edge]
    # One endpoint hits a person box and another hits the graphics mask in the provided edge.
    expected_matches = len(known_edge["pts_cur"]) - 2
    if mode == "generate_matches" and find_spec("torch") and find_spec("networkx"):
        import torch
        def match_descriptors(data):
            a, b = (data[key]["descriptors"][0].argmax(dim=1) for key in ("image0", "image1"))
            pairs = torch.nonzero(a[:, None] == b)
            return dict(matches=[pairs], scores=[torch.ones(len(pairs))])
        edges = match_keyframes(frames, device="cpu", matcher=match_descriptors)
        assert len(edges) == 1 and edges[0]["num_matches"] >= 10
        expected_matches = edges[0]["num_matches"]

    gallery = Path.cwd() / "review"
    result = calibrate_keyframes(frames, matches=edges, tripod_init=tripod, distort_init=[[0.]],
                                 detection_workers=2, visualization_dir=gallery, auto_junctions=True)
    assert list(result.cameras) == [91000, 71]
    assert result.stage2["auto_junctions"]["counts"]["keep"] > 0
    assert result.stage2["observations"]["sift_matches"] == expected_matches
    if mode == "provided_matches":
        assert "torch" not in sys.modules and "lightglue" not in sys.modules
    rows = json.loads((gallery / "frames.json").read_text(encoding="utf-8"))["frames"]
    assert {row["frame_id"] for row in rows} == set(result.cameras)
    assert all((gallery / row["distorted"]).is_file() for row in rows)
    assert (gallery / "sift_pairs.html").is_file()

    runtime = calibration_api.__package__
    assert f"{runtime}.joint_refine_estimate" not in sys.modules
    assert f"{runtime}.viz_compare_frames" not in sys.modules
    sources = import_module(f"{runtime}.sources")
    cache = import_module(f"{runtime}.solver.calibration_cache")
    snapshot = Path.cwd() / "fitted_source"
    files = sources.freeze_solver_package(snapshot)
    assert all(sources.file_digest(snapshot / name) == digest for name, digest in files.items())
    assert cache.input_fingerprint(Path.cwd()) == cache.input_fingerprint(Path.cwd(), snapshot)
    assert sys.path == original_path
    assert all(sys.modules[name] is module for name, module in host_modules.items())
    assert not any(name == "analysis" or name.startswith("analysis.") for name in sys.modules)

if __name__ == "__main__":
    main()
"""


def make_host_inputs():
    # Reuse the normal API's synthetic cameras; no repository helpers are imported by the host.
    from .inputs import make_inputs
    from utils import project

    frames, tripod, edge = make_inputs()
    x, y = np.meshgrid(np.arange(-28., 29., 7.), np.arange(-18., 19., 6.))
    world = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    for frame in frames:
        frame["image_bgr"][:] = (40, 135, 65)
        points = project(world, frame["K"], frame["w2c"], frame["dist_coeffs"])
        frame["loc_feats"] = dict(keypoints=points, descriptors=np.eye(128, dtype=np.float32)[:len(points)],
                                  scales=np.ones(len(points)), oris=np.zeros(len(points)), image_size=(480, 240))
    return frames, tripod, edge


class EmbeddedPackageTests(unittest.TestCase):
    def run_host(self, whole_checkout, mode="generate_matches"):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            host = root / "host"
            vendor = host / "broadcast" / "video" / "renamed_ptz"
            vendor.parent.mkdir(parents=True)
            (host / "broadcast" / "__init__.py").touch()
            (vendor.parent / "__init__.py").touch()
            # Include every importable root facade for the whole-checkout layout.
            runtime = vendor / "joinestimate" if whole_checkout else vendor
            shutil.copytree(REPO / "joinestimate", runtime, ignore=shutil.ignore_patterns("__pycache__"))
            if whole_checkout:
                for path in REPO.glob("*.py"):
                    shutil.copy2(path, vendor / path.name)

            for name in HOST_MODULES:
                (host / f"{name}.py").write_text("# Existing unrelated business-system module.\n")
            (host / "lightglue.py").write_text('raise AssertionError("host provided a matcher")\n')
            if mode == "provided_matches":
                (host / "torch.py").write_text('raise AssertionError("precomputed matches must work without torch")\n')
            (host / "application.py").write_text(HOST_CLIENT, encoding="utf-8")
            (host / "inputs.pickle").write_bytes(pickle.dumps(make_host_inputs()))
            elsewhere = root / "external_working_dir"
            elsewhere.mkdir()
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            process = subprocess.run(
                [sys.executable, "-E", str(host / "application.py"), mode, *HOST_MODULES],
                cwd=elsewhere, env=env, capture_output=True, text=True, errors="replace", timeout=120,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    def test_renamed_runtime_under_host(self):
        self.run_host(whole_checkout=False)

    def test_precomputed_matches_calibrate_without_matcher_dependencies(self):
        self.run_host(whole_checkout=False, mode="provided_matches")

    def test_whole_checkout_under_host(self):
        self.run_host(whole_checkout=True)

"""Compare the previously released calibration with parallel detection and batched SIFT."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil

PROJECT = Path(__file__).resolve().parents[1]
DATA = Path("D:/work_data/virtualAds_data")
PREVIOUS = DATA / "runtime_optimization" / "optimized"
OUT = DATA / "runtime_parallel_batch"
WORKER_CPUS = [20, 22, 28, 30]
WORKER_MODULE = "joinestimate/detection/parallel_paint_detection.py"


def load_harness(out):
    """Use the same immutable capture, import isolation and metrics as the first study."""
    source = PROJECT / "analysis/run_runtime_optimization.py"
    current_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    protocol = out / "protocol.json"
    sha = json.loads(protocol.read_text(encoding="utf-8")).get("harness_sha256") if protocol.is_file() else None
    if sha is None:
        # Early studies recorded the harness only in each actual run's timing.
        recorded = {json.loads(path.read_text(encoding="utf-8"))["runner_sha256"]
                    for path in out.glob("*/*/timing.json") if path.parent.name in ("raw_original", "mount_plus")}
        if len(recorded) > 1:
            raise ValueError("The recorded runs use different harness versions")
        sha = next(iter(recorded), current_sha)
    archived = out / "runner_versions" / f"{sha}.py"
    archived.parent.mkdir(parents=True, exist_ok=True)
    if not archived.exists():
        if sha != current_sha:
            raise FileNotFoundError(f"Missing archived harness: {archived}")
        shutil.copyfile(source, archived)
    if hashlib.sha256(archived.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Archived runner hash mismatch: {archived}")
    os.environ["JOIN_RUNTIME_PROJECT"] = str(PROJECT)
    spec = importlib.util.spec_from_file_location("parallel_batch_harness", archived)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    return harness


def prepare(h, out, variant, *, prior=PREVIOUS, baseline_cpus=(24,), added_modules=(WORKER_MODULE,),
            plan_options=None):
    previous = h.read_json(prior / "plan.json")
    source = Path(previous["source"])
    if h.digest(source / h.CACHE) != previous["source_cache_sha256"]:
        raise ValueError("Previous prepared camera/observation source changed")
    if h.digest(previous["match_result"]) != previous["match_sha256"]:
        raise ValueError("Previous SIFT graph changed")
    if not (out / "protocol.json").is_file():
        protected = set(h.protected_files())
        protected.update(p for p in prior.rglob("*")
                         if p.is_file() and "__pycache__" not in p.parts)
        h.write_json(out / "protected_sha256.json", {str(p): h.digest(p) for p in sorted(protected)})
        h.write_json(out / "protocol.json", dict(
            harness_sha256=h.digest(h.__file__),
            source=str(source), source_cache_sha256=previous["source_cache_sha256"],
            match_result=previous["match_result"], match_sha256=previous["match_sha256"],
            matching=dict(reused=True, measured_this_run=False),
            reference=str(prior), cases=list(h.CASES), driver_cpu=24,
            baseline_workers=len(baseline_cpus), optimized_workers=4, optimized_worker_cpus=WORKER_CPUS,
            timing="Each timed pipeline includes both actual solves, all original image detections, saves and worker startup/shutdown. Matching is reused in both trials."))
    h.verify_protected(out)
    target = out / variant
    if target.exists():
        raise FileExistsError(target)
    initial = prior / "run_record"
    origin = initial if variant == "baseline" else PROJECT
    names = list(previous["source_hashes"])
    if variant == "optimized":
        names = list(runpy.run_path(str(PROJECT / "joinestimate/sources.py"))["TWO_STAGE_SOURCES"])
        names.extend(name for name in added_modules if name not in names)
    for name, expected in previous["source_hashes"].items():
        if h.digest(initial / name) != expected:
            raise ValueError(f"Previous optimized source changed: {name}")
    hashes = {name: h.digest(origin / name) for name in names}
    snapshot = target / "run_record"
    for name in names:
        dest = snapshot / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin / name, dest)
        if h.digest(dest) != hashes[name]:
            raise ValueError(f"File changed during freeze: {name}")
    (snapshot / "analysis/__init__.py").write_text("", encoding="utf-8")
    changed = [name for name, sha in hashes.items() if previous["source_hashes"].get(name) != sha]
    plan = dict(previous, source_hashes=hashes, source_origin=str(origin),
                variant=variant, source_differences_from_baseline=changed,
                detection_workers=len(baseline_cpus) if variant == "baseline" else len(WORKER_CPUS),
                detector_cpus=list(baseline_cpus) if variant == "baseline" else WORKER_CPUS,
                runtime_optimization_protocol=str(out / "protocol.json"))
    plan.update(plan_options or {})
    h.write_json(target / "plan.json", plan)
    support = out / "audit_support"
    support.mkdir(exist_ok=True)
    helper = "straight_projection_errors.py"
    old_helper = prior.parent / "audit_support" / helper
    if not (support / helper).exists():
        shutil.copyfile(old_helper, support / helper)
    if h.digest(support / helper) != h.digest(old_helper):
        raise ValueError("Projection scoring helper changed")
    print(json.dumps(dict(prepared=variant, changed_files=changed, snapshot=str(snapshot))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "probe", "run", "compare"))
    parser.add_argument("--variant", choices=("baseline", "optimized"), default="baseline")
    parser.add_argument("--case", choices=("raw_original", "mount_plus"), default="raw_original")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    h = load_harness(out)
    if args.step == "prepare":
        prepare(h, out, args.variant)
    elif args.step == "compare":
        h.compare(out, 24)
    else:
        h.run_child(out, args.variant, args.case, 24, probe=args.step == "probe")


if __name__ == "__main__":
    main()

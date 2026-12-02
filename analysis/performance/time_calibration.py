"""Measure a production calibration with the host's in-memory inputs."""
import argparse
from importlib import import_module
import json
from time import perf_counter


def time_calibration(frames, *, matches=None, **calibration_options):
    """Run one calibration and return its recorded stage timings and observation counts."""
    from joinestimate import calibrate_keyframes

    start = perf_counter()
    result = calibrate_keyframes(frames, matches=matches, **calibration_options)
    elapsed = perf_counter() - start
    return dict(frames=len(result.cameras), supplied_matches=matches is not None,
                observations=result.stage2["observations"], call_wall_seconds=elapsed,
                stage1_nfev=result.stage1["nfev"], stage2_nfev=result.stage2["nfev"],
                timing=result.timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factory", help="Host module:function returning keyword arguments for calibrate_keyframes")
    args = parser.parse_args()
    module_name, separator, name = args.factory.partition(":")
    if not separator or not module_name or not name:
        parser.error("Expected module:function")
    inputs = getattr(import_module(module_name), name)()
    print(json.dumps(time_calibration(**inputs), indent=2, allow_nan=False))

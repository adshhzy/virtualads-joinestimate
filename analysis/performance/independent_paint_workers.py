"""Study-only four-process detector transport using separate files instead of shared semaphores."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import importlib
import os
import pickle
import subprocess
import sys
import tempfile
from time import monotonic


def _load(path):
    with path.open('rb') as stream:
        return pickle.load(stream)


def _save(path, value):
    with path.open('wb') as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)


def child(snapshot, directory, slot):
    sys.path[:0] = [str(snapshot), str(snapshot/'analysis')]
    module = ('joinestimate.detection.parallel_paint_detection' if (snapshot / 'joinestimate').is_dir()
              else 'analysis.parallel_paint_detection')
    native = importlib.import_module(module)
    if not Path(native.__file__).resolve().is_relative_to(snapshot):
        raise RuntimeError('Frame detector was loaded outside its variant snapshot')
    args, cpu, jobs = _load(directory/f'{slot}.input')
    detector = native._FrameDetector(*args, cpu=cpu)
    results = [detector.measure(job) for job in jobs]
    _save(directory/f'{slot}.output', results)


def measure_frames(jobs, image_dir, settings, width, length, *, workers, cpus):
    if workers != 4 or len(set(cpus)) != workers:
        raise ValueError('This paired experiment requires four distinct detector CPUs')
    jobs = list(jobs)
    if len(jobs) < workers or len({job[0] for job in jobs}) != len(jobs):
        raise ValueError('Expected distinct frame IDs and at least one job for each worker')
    # The isolated pipeline imports its own frame detector before installing this transport.
    native = sys.modules['analysis.run_two_stage']
    snapshot = Path(native.__file__).resolve().parents[1]
    source = Path(__file__).resolve()
    transport_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    args = (image_dir, settings, width, length)
    slots = [jobs[i::workers] for i in range(workers)]
    with tempfile.TemporaryDirectory(prefix='pitch-detector-') as scratch, ExitStack() as files:
        directory = Path(scratch)
        processes = []
        deadline = monotonic() + 100.0
        try:
            for i, batch in enumerate(slots):
                _save(directory/f'{i}.input', (args, cpus[i], batch))
                log = files.enter_context((directory/f'{i}.log').open('wb'))
                processes.append(subprocess.Popen(
                    [sys.executable, str(source), str(snapshot), str(directory), str(i)],
                    cwd=snapshot, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT))
            for i, process in enumerate(processes):
                if process.wait(timeout=max(.01, deadline-monotonic())):
                    log = (directory/f'{i}.log').read_text(encoding='utf-8', errors='replace')
                    raise RuntimeError(f'Detector slot {i} exited {process.returncode}: {log[-3000:]}')
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
            for process in processes:
                process.wait()
        outputs = [None] * len(jobs)
        pids = set()
        for i, batch in enumerate(slots):
            values = _load(directory/f'{i}.output')
            if len(values) != len(batch):
                raise RuntimeError(f'Incomplete detector slot {i}')
            worker_pid = values[0][2]['pid']
            pids.add(worker_pid)
            for k, (job, (marks, audit, info)) in enumerate(zip(batch, values, strict=True)):
                if (job[0] != audit['frame_id'] or info['pid'] != worker_pid
                        or info['cpu_affinity'] != [cpus[i]] or info['opencv_threads'] != 1):
                    raise RuntimeError(f'Unexpected frame identity or worker binding in slot {i}')
                info = dict(info, transport='independent_subprocess_round_robin',
                            transport_sha256=transport_sha, transport_file=str(source))
                outputs[i + k*workers] = marks, audit, info
        if len(pids) != workers:
            raise RuntimeError('Distinct worker count does not match the requested four processes')
    yield from outputs


if __name__ == '__main__':
    child(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3]))

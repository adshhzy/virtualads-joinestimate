"""Build the VirtualAds source bundle directly from the vendorable Python package."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent
DEFAULT_OUTPUT = HERE / "joinestimate_online_integration.zip"


def build_bundle(output=DEFAULT_OUTPUT):
    output = Path(output)
    files = {
        "init_key_frame_online_process.py": HERE / "init_key_frame_online_process.py",
        "viz_compare_frames.py": REPOSITORY / "viz_compare_frames.py",
        "requirements-calibration.txt": REPOSITORY / "requirements-calibration.txt",
    }
    for source in (REPOSITORY / "joinestimate").rglob("*.py"):
        files[source.relative_to(REPOSITORY).as_posix()] = source
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, "w") as archive:
            for name, source in sorted(files.items()):
                # Use stable member metadata so identical sources produce identical archives.
                member = ZipInfo(name)
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                archive.writestr(member, source.read_bytes(), ZIP_DEFLATED)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    print(build_bundle(parser.parse_args().output))

"""Verify the public weights, CUDA prediction and report export on synthetic data."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import torch

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New local test directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Install a CUDA-enabled PyTorch build before running the GPU smoke test.")
    models = ROOT / "models"
    manifest = json.loads((models / "checksums.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        actual = hashlib.sha256((models/name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Published weight checksum mismatch: {name}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    crop = output/"synthetic"
    detection = output/"precise"
    measurement = output/"measurement"
    report = output/"report"
    run("tools/make_demo.py", "--output", crop)
    for mode, dest in (("--engineering-v4-precise", detection), ("--experimental", output/"v1")):
        run("-m", "tile_inference.detector", "--crop-dir", crop, "--output", dest, mode)
        record = json.loads((dest/"run.json").read_text(encoding="utf-8"))
        if not record["windows"] or not (dest/"candidate_mask.png").is_file():
            raise RuntimeError(f"No valid GPU prediction output for {mode}")
    run("-m", "distress_analysis.measure", "--crop-dir", crop,
        "--mask", crop/"reference_mask.png", "--output", measurement)
    run("-m", "distress_analysis.reporting", "--crop-dir", crop, "--measurement", measurement, "--output", report)
    result = json.loads((report/"report.json").read_text(encoding="utf-8"))
    if not result["cracks"] or not (report/"index.html").is_file():
        raise RuntimeError("Synthetic reference did not produce a report.")
    with ZipFile(report/"cracks.xlsx") as book:
        if book.testzip() is not None or "xl/worksheets/sheet1.xml" not in book.namelist():
            raise RuntimeError("Excel workbook validation failed.")
    print(f"Verified {len(manifest)} weights, CUDA on {torch.cuda.get_device_name(0)}, and {report/'index.html'}")


if __name__ == "__main__":
    main()

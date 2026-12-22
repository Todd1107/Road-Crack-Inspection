"""Detect on exported outdoor crops, keeping a checkpoint for each success."""

import argparse
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import cv2 as cv
import torch

from .detector import PROFILE, digest, run_session


def write_index(output, rows):
    temp = output / "batch.pending.json"
    temp.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(output / "batch.json")


def batch(crop_root, output, engineering=False):
    inputs = [path for path in sorted(crop_root.iterdir()) if path.is_dir() and (path/"crop.json").is_file()]
    if not inputs:
        raise ValueError("目录下未找到含 crop.json 的裁剪项目。")
    if not torch.cuda.is_available():
        raise RuntimeError("批量推理需要 CUDA。已有报告可直接打开。")
    cv.setNumThreads(2)
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    mode = "v4_precise" if engineering == "v4_precise" else "v4" if engineering else False
    for crop in inputs:
        key = crop.name
        destination = output / key
        try:
            signature = {"image": digest(crop/"cropped_panorama.png"), "geometry": digest(crop/"crop.json"),
                         "profile": digest(PROFILE), "scheme": mode or "balanced"}
            if mode == "v4_precise":
                from .engineering import PRECISION_REVISION
                signature["precision_revision"] = PRECISION_REVISION
            if destination.exists():
                record = json.loads((destination/"batch_input.json").read_text(encoding="utf-8"))
                prediction = destination / ("prediction_v4" if engineering else "prediction")
                if signature != record or not all((destination/name).is_file()
                                                  for name in ("crop.json", "cropped_panorama.png")) or not all(
                                                      (prediction/name).is_file()
                                                      for name in ("candidate_mask.png", "review.png", "run.json")):
                    raise ValueError("已存在其他输入或方案的结果。请使用新的批次输出目录。")
                status = "reused"
            else:
                print(f"{key} · GPU 分块推理", flush=True)
                # Rename completed results only. An interrupted job leaves its partial output available for diagnosis.
                with TemporaryDirectory(dir=output, prefix=".batch_") as temp:
                    project = Path(temp) / "project"
                    project.mkdir()
                    for name in ("crop.json", "cropped_panorama.png"):
                        copy2(crop / name, project / name)
                    prediction = project / ("prediction_v4" if engineering else "prediction")
                    # Keep the input in the final batch project and record its final location.
                    run_session(None, prediction, crop_dir=project, experimental=mode)
                    completed = prediction / "run.json"
                    metadata = json.loads(completed.read_text(encoding="utf-8"))
                    metadata["input_image"] = str((destination / "cropped_panorama.png").resolve())
                    completed.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                    (project/"batch_input.json").write_text(json.dumps(signature), encoding="utf-8")
                    project.rename(destination)
                status = "complete"
            rows[key] = {"status": status, "result": str(destination.resolve())}
            print(f"{key} · {'复用已有结果' if status == 'reused' else '检测完成'}", flush=True)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            rows[key] = {"status": "failed", "error": str(error)}
            print(f"{key} · {error}", flush=True)
        write_index(output, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    schemes = parser.add_mutually_exclusive_group()
    schemes.add_argument("--engineering-v4", dest="engineering", action="store_const", const="v4")
    schemes.add_argument("--engineering-v4-precise", dest="engineering", action="store_const", const="v4_precise")
    args = parser.parse_args()
    rows = batch(args.crop_root, args.output, args.engineering_v4)
    if any(row["status"] == "failed" for row in rows.values()):
        raise SystemExit(f"部分裁剪处理失败，详细记录见 {args.output / 'batch.json'}")


if __name__ == "__main__":
    main()

"""Portable HTML, CSV, workbook and image export for a completed review."""

import argparse
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from panorama_crop.road_crop import read_binary, read_cropped_panorama, write_image
from .calibration import scale_from_points


FIELDS = {
    "crack_id": "裂缝编号", "morphology": "形态初判", "direction": "方向初判",
    "length_px": "骨架长度 px", "median_width_px": "中位宽 px", "p90_width_px": "P90 宽 px",
    "area_px2": "裂口面积 px²", "length_mm": "估算长度 mm", "median_width_mm": "估算中位宽 mm",
    "p90_width_mm": "估算 P90 宽 mm", "area_mm2": "估算面积 mm²",
    "touches_measurement_boundary": "触及复核边界", "xmin_px": "全景左上 X px",
    "ymin_px": "全景左上 Y px", "xmax_exclusive_px": "全景右界 X px",
    "ymax_exclusive_px": "全景下界 Y px", "review_note": "分型提示",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def preview(image, mask, path, color, labels=()):
    longest = max(mask.shape)
    size = min(1, 1800 / longest)
    if size < 1:
        image = cv.resize(image, None, fx=size, fy=size, interpolation=cv.INTER_AREA)
        mask = cv.resize(mask.astype(np.float32), (image.shape[1], image.shape[0]),
                         interpolation=cv.INTER_AREA) > 0
    else:
        image = image.copy()
    image[mask] = image[mask] * .35 + np.asarray(color) * .65
    for text, x, y in labels:
        x = max(1, min(image.shape[1]-27, round(x*size)))
        y = max(13, min(image.shape[0]-2, round(y*size)))
        cv.putText(image, text, (x,y), cv.FONT_HERSHEY_SIMPLEX, .44, (20,25,30), 3, cv.LINE_AA)
        cv.putText(image, text, (x,y), cv.FONT_HERSHEY_SIMPLEX, .44, (255,255,255), 1, cv.LINE_AA)
    write_image(path, image)


def workbook(path, columns, rows, summary, groups):
    import xlsxwriter

    with xlsxwriter.Workbook(str(path), {"strings_to_formulas": False, "strings_to_urls": False}) as book:
        header = book.add_format({"bold": True, "bg_color": "#DCEDE9"})
        overview = book.add_worksheet("路段统计")
        overview.set_column(0, 0, 29)
        overview.set_column(1, 1, 48)
        overview.write_row(0, 0, ["项目", "结果"], header)
        for i, (label, value) in enumerate(summary.items(), 1):
            overview.write_row(i, 0, [label, value])
        sheet = book.add_worksheet("逐条裂缝")
        sheet.freeze_panes(1, 1)
        sheet.set_column(0, 0, 28)
        sheet.set_column(1, len(columns)-1, 20)
        sheet.write_row(0, 0, [FIELDS[key] for key in columns], header)
        for i, row in enumerate(rows, 1):
            sheet.write_row(i, 0, [row.get(key) for key in columns])
        sheet.autofilter(0, 0, len(rows), len(columns)-1)
        breakdown = book.add_worksheet("初步分型汇总")
        breakdown.set_column(0, 2, 23)
        breakdown.write_row(0, 0, ["分型维度", "初判类别", "段数"], header)
        index = 1
        for axis, counts in groups.items():
            for category, count in counts.items():
                breakdown.write_row(index, 0, [axis, category, count])
                index += 1


def html_file(path, columns, rows, summary, groups):
    def cell(value):
        return escape(str(value)) if value is not None else "—"

    totals = "".join(f"<tr><th>{cell(k)}</th><td>{cell(v)}</td></tr>" for k, v in summary.items())
    headings = "".join(f"<th>{FIELDS[key]}</th>" for key in columns)
    items = "".join("<tr>" + "".join(f"<td>{cell(row.get(key))}</td>" for key in columns) + "</tr>"
                    for row in rows)
    if not items:
        items = f'<tr><td colspan="{len(columns)}">已复核范围内无确认裂缝。</td></tr>'
    counts = "".join(f"<tr><td>{cell(axis)}</td><td>{cell(category)}</td><td>{count}</td></tr>"
                     for axis, group in groups.items() for category, count in group.items())
    breakdown = (f"<h2>初步分型汇总</h2><table><tr><th>维度</th><th>类别</th><th>段数</th></tr>"
                 f"{counts}</table>") if counts else ""
    path.write_text(f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>室外路面裂缝巡检报告</title>
<style>
body{{font:16px system-ui;margin:2rem auto;padding:0 1rem;max-width:1080px;color:#172a32}}
a{{color:#126553}} img{{max-width:100%;display:block}} table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;border-bottom:1px solid #cfdbdc;padding:.45rem;white-space:nowrap}}
.scroll{{overflow-x:auto}} .views{{display:grid;grid-template-columns:repeat(2,1fr);gap:1.2rem}}
</style>
<h1>室外路面裂缝巡检报告</h1>
<p><a href="cracks.xlsx">Excel</a> · <a href="cracks.csv">CSV</a> · <a href="report.json">JSON</a> ·
<a href="confirmed_mask.png">原尺度掩膜</a> · <a href="reviewed_area.png">已审范围</a> ·
<a href="skeleton.png">原尺度骨架</a></p>
<table>{totals}</table>
<div class="views">
<section><h2>确认裂缝与段号</h2><img src="review_overlay.jpg" alt="确认裂缝与简短段号叠图"></section>
<section><h2>骨架</h2><img src="skeleton_overlay.jpg" alt="裂缝骨架叠图"></section>
</div>
{breakdown}<h2>逐条量测与分型</h2><div class="scroll"><table><thead><tr>{headings}</tr></thead>
<tbody>{items}</tbody></table></div>
<p>长度包含可见支路。触及复核边界的裂缝只量测可见部分。
面积占比的分母是已复核路面面积。分型为几何初判。</p>
</html>""", encoding="utf-8")


def export_report(crop_dir, measurement, destination, calibration=None):
    image, crop = read_cropped_panorama(crop_dir)
    measured = read_json(measurement / "measurements.json")
    if measured.get("session") != crop["session"] or measured.get("crop_origin_xy_px") != crop["crop_origin_xy_px"]:
        raise ValueError("量测记录与裁剪坐标不一致。")
    valid = image[:, :, 3] > 0
    confirmed = read_binary(measurement / "reviewed_crack_mask.png", valid.shape)
    area = read_binary(measurement / "measurement_domain.png", valid.shape)
    skeleton = read_binary(measurement / "skeleton.png", valid.shape)
    if np.any((confirmed & ~area) | (area & ~valid) | (skeleton & ~confirmed)):
        raise ValueError("量测结果的掩膜或复核范围不一致。")
    typed = measurement / "crack_types.json"
    rows = [dict(row) for row in (read_json(typed) if typed.is_file() else measured)["cracks"]]
    crack_px, reviewed_px = int(confirmed.sum()), int(area.sum())
    if len(rows) != measured["crack_count"] or sum(row["area_px2"] for row in rows) != crack_px:
        raise ValueError("逐条量测与确认裂缝面积不一致。")
    scale = None
    if calibration is not None:
        scale = scale_from_points(calibration["points_crop_xy"], calibration["distance_mm"], valid)
        for row in rows:
            ratio = scale["mm_per_px"]
            for key in ("length", "median_width", "p90_width"):
                row[f"{key}_mm"] = round(row[f"{key}_px"] * ratio, 3)
            row["area_mm2"] = round(row["area_px2"] * ratio ** 2, 3)
    summary = {
        "路段": crop["session"], "确认裂缝段数": len(rows), "有效路面 px²": int(valid.sum()),
        "已复核面积 px²": reviewed_px, "确认裂口面积 px²": crack_px,
        "骨架总长度 px": round(sum(row["length_px"] for row in rows), 3),
        "开口面积占已审面积": f"{crack_px / reviewed_px:.4%}" if reviewed_px else "无已审面积",
        "尺度说明": f"两点局部估算 {scale['mm_per_px']:.6g} mm/px，沿路段待核验" if scale else "像素量测",
    }
    source_review = Path(measured["source_mask"]).parent / "review.json"
    provenance = read_json(source_review) if source_review.is_file() else {}
    if provenance.get("detection_profile"):
        summary["候选来源"] = provenance["detection_profile"]
    if rows:
        summary["各段中位宽的中位数 px"] = round(float(np.median([row["median_width_px"] for row in rows])), 3)
    groups = {label: dict(sorted(Counter(row.get(key, "待复核") for row in rows).items()))
              for key, label in (("morphology", "形态"), ("direction", "方向"))}
    columns = [key for key in FIELDS if scale or not key.endswith(("_mm", "_mm2"))]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".report_") as temporary:
        stage = Path(temporary) / "report"
        stage.mkdir()
        for source, output in (("reviewed_crack_mask.png", "confirmed_mask.png"),
                               ("measurement_domain.png", "reviewed_area.png"), ("skeleton.png", "skeleton.png")):
            copyfile(measurement / source, stage / output)
        ox, oy = crop["crop_origin_xy_px"]
        labels = [(row["crack_id"].rsplit("_", 1)[-1], row["xmin_px"]-ox, row["ymin_px"]-oy)
                  for row in rows]
        preview(image[:, :, :3], confirmed, stage / "review_overlay.jpg", (35, 210, 75), labels)
        preview(image[:, :, :3], skeleton, stage / "skeleton_overlay.jpg", (210, 200, 20))
        with (stage / "cracks.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows([row.get(key) for key in columns] for row in rows)
        workbook(stage / "cracks.xlsx", columns, rows, summary, groups)
        html_file(stage / "index.html", columns, rows, summary, groups)
        (stage / "report.json").write_text(json.dumps(
            {"summary": summary, "calibration": scale, "review": provenance, "cracks": rows,
             "typing_summary": groups},
            ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop-dir", type=Path, required=True)
    parser.add_argument("--measurement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    export_report(args.crop_dir, args.measurement, args.output,
                  read_json(args.calibration) if args.calibration else None)


if __name__ == "__main__":
    main()

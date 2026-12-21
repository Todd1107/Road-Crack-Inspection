"""Describe visible components without modifying the mask or the measured skeleton."""
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from distress_analysis.measure import FIELDS, skeleton_graph
from panorama_crop.road_crop import read_binary

TYPE_FIELDS = ("morphology","direction","angle_deg","closed_cells","review_note")


def validate_centerline(points, shape):
    if len(points)==0:
        return np.empty((0,2))
    line = np.asarray(points,dtype=float)
    if (line.ndim!=2 or line.shape[1]!=2 or len(line)<2 or not np.isfinite(line).all()
            or np.any(line<0) or np.any(line>=np.asarray(shape[::-1]))
            or np.any(np.linalg.norm(np.diff(line,axis=0),axis=1)<1)):
        raise ValueError("道路中心线至少需要两个不同的图内点，请撤销重合点或清空方向线。")
    return line


def road_angles(points, axis, line):
    start, vectors = line[:-1], np.diff(line,axis=0)
    lengths = np.linalg.norm(vectors,axis=1)
    samples = points[np.linspace(0,len(points)-1,min(40,len(points)),dtype=int)]
    delta = samples[:,None,:]-start
    fraction = np.clip(np.sum(delta*vectors,axis=2)/lengths**2,0,1)
    residual = delta-fraction[:,:,None]*vectors
    nearest = np.sum(residual**2,axis=2).argmin(axis=1)
    cosine = np.abs(vectors[nearest]@axis / lengths[nearest])
    return np.degrees(np.arccos(np.clip(cosine,0,1)))


def direction(angle):
    if angle<=30:
        return "纵向"
    if angle>=60:
        return "横向"
    return "斜向"


def describe(mask, skeleton, xy, line, row):
    notes = []
    if row["touches_measurement_boundary"]:
        notes.append("触及复核或裁剪边界")
    # Exclude tiny pinholes and very short spurs only when describing shape.
    # The original measurement still includes every visible skeleton edge.
    _,_,stats,_ = cv.connectedComponentsWithStats(np.pad(~mask,1,constant_values=True).astype(np.uint8),
                                                  connectivity=4)
    cells = int(np.count_nonzero(stats[2:,cv.CC_STAT_AREA]>=max(25,row["median_width_px"]**2)))
    result = dict(morphology="待复核",direction="待复核",angle_deg=None,closed_cells=cells)
    if row["length_px"]<25 or skeleton.sum()<10:
        notes.append("可见段过短")
    else:
        trimmed = skeleton.copy()
        for _ in range(min(14,max(5,round(row["median_width_px"]*1.5)))):
            _,degree = skeleton_graph(trimmed)
            trimmed[degree==1] = False
        _,degree = skeleton_graph(trimmed)
        branched = int((degree==1).sum())>=3 and (degree>2).any()
        if cells>=2 and (degree>2).any():
            result["morphology"]="网状候选"
        elif cells:
            result["morphology"]="带闭环"
        elif branched:
            result["morphology"]="分支状"
        else:
            result["morphology"]="线状"
        points = np.argwhere(skeleton)[:,::-1]+xy
        values, axes = np.linalg.eigh(np.cov(points.T))
        if cells or values[1]<4*values[0]:
            notes.append("多方向或主轴不明确")
        elif not len(line):
            notes.append("待绘道路中心线")
        else:
            angles = road_angles(points,axes[:,-1],line)
            if direction(angles.min())!=direction(angles.max()):
                notes.append("跨越弯道方向分界")
            else:
                median = float(np.median(angles))
                result.update(direction=direction(median),angle_deg=round(median,2))
                if min(abs(median-30),abs(median-60))<5:
                    notes.append("靠近角度阈值")
    result["review_note"]="、".join(notes)
    return result


def classify(report_dir, centerline=()):
    report_dir = Path(report_dir)
    report = json.loads((report_dir/"measurements.json").read_text(encoding="utf8"))
    mask = read_binary(report_dir/"reviewed_crack_mask.png")
    skeleton = read_binary(report_dir/"skeleton.png",mask.shape)
    if (skeleton & ~mask).any():
        raise ValueError("骨架超出所选裂缝范围。")
    line = validate_centerline(centerline,mask.shape)
    ox,oy = report.get("crop_origin_xy_px",[0,0])
    rows = []
    if mask.any():
        # Use the same bounding rectangle and label order as measure_components.
        x,y,w,h = cv.boundingRect(mask.astype(np.uint8))
        count,labels,stats,_ = cv.connectedComponentsWithStats(mask[y:y+h,x:x+w].astype(np.uint8),connectivity=8)
        if count-1!=len(report["cracks"]):
            raise ValueError("量测记录与已审掩膜数量不一致。")
        for index,row in enumerate(report["cracks"],1):
            left,top,width,height,area = map(int,stats[index])
            u,v = x+left,y+top
            if (u+ox,v+oy,area)!=(row["xmin_px"],row["ymin_px"],row["area_px2"]):
                raise ValueError("量测记录与已审掩膜坐标不一致。")
            component = labels[top:top+height,left:left+width]==index
            center = skeleton[v:v+height,u:u+width] & component
            rows.append(row | describe(component,center,(u,v),line,row))
    elif report["cracks"]:
        raise ValueError("已审掩膜与量测表不一致。")
    data = dict(session=report["session"],method="geometry_draft_v1",status="pending_review",
                centerline_crop_xy_px=line.tolist(),crop_origin_xy_px=[ox,oy],
                direction_thresholds_deg=[30,60],cracks=rows)
    with (report_dir/"crack_types.csv").open("w",encoding="utf-8-sig",newline="") as table:
        writer = csv.DictWriter(table,fieldnames=FIELDS+TYPE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (report_dir/"crack_types.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),
                                              encoding="utf8")
    return data

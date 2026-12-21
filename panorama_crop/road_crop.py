"""Crop a native-scale outdoor panorama by automatic evidence or Labelme polygons."""
import argparse
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
PANORAMA_PROJECT = Path(os.environ["ROAD_PANORAMA_PROJECT"]).expanduser().resolve() if os.environ.get(
    "ROAD_PANORAMA_PROJECT") else None
PANORAMAS = PANORAMA_PROJECT / "converted" if PANORAMA_PROJECT else PROJECT / "panoramas"
MASK_NAME = "usable_road_mask.png"


def read_image(path):
    """Decode after Python opens the file so Windows Unicode paths work."""
    data = Path(path).read_bytes()
    if not data:
        raise ValueError(f"Empty image file: {path}")
    image = cv.imdecode(np.frombuffer(data, dtype=np.uint8), cv.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return image


def read_panorama(session):
    if not session or session in {".", ".."} or Path(session).name != session:
        raise ValueError("An outdoor session folder name is required.")
    source = PANORAMAS / session
    meta = json.loads((source / "metadata.json").read_text(encoding="utf8"))
    if meta.get("detail_atlas"):
        raise ValueError("This session requires reading the native-resolution detail atlas.")
    image = read_image(source / "panorama.png")
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"Expected a four-channel panorama: {source}")
    return image, meta


def read_binary(path, shape=None):
    image = read_image(path)
    if image is not None and image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    if image is None or image.ndim != 2 or np.any((image != 0) & (image != 255)):
        raise ValueError(f"Expected a single-channel 0/255 mask: {path}")
    if shape is not None and image.shape != shape:
        raise ValueError(f"Expected mask size {shape}, got {image.shape}: {path}")
    return image > 0


def write_image(path, image):
    path = Path(path)
    ok, encoded = cv.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Could not save {path}")
    path.write_bytes(encoded.tobytes())


def write_binary(path, mask):
    write_image(path, mask.astype(np.uint8) * 255)


def automatic_scope(image, coverage):
    """Find substantial ground components and flag sustained low-quality/vegetated blocks."""
    h, w = coverage.shape
    small_shape = ((w+3)//4, (h+3)//4)
    weight = cv.resize(coverage.astype(np.uint8)*255, small_shape, interpolation=cv.INTER_AREA)
    interior = (weight.reshape(small_shape[::-1]) >= 235).astype(np.uint8)
    kernel = np.ones((7,7), np.uint8)
    opened = cv.morphologyEx(interior, cv.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv.connectedComponentsWithStats(opened, connectivity=8)
    if count == 1:
        # A narrow or tiny capture has insufficient evidence to trim its coverage.
        return coverage.copy(), {"status":"coverage_only", "rejected_fragments_px":0,
                                  "rejected_quality_px":0, "rejected_vegetation_px":0, "quality_tiles":0}
    areas = stats[1:,cv.CC_STAT_AREA]
    keep = np.r_[False, areas >= max(32, .004 * areas.max())]
    ground = cv.dilate(keep[labels].astype(np.uint8),np.ones((5,5),np.uint8)) > 0
    ground = cv.resize(ground.astype(np.uint8),(w,h),interpolation=cv.INTER_NEAREST).reshape(h,w)>0
    ground &= coverage
    fragments = int(coverage.sum()-ground.sum())

    small = cv.resize(image[:,:,:3],small_shape,interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(small,cv.COLOR_BGR2GRAY).reshape(small_shape[::-1])
    gray = gray.astype(np.float32)
    lap = np.abs(cv.Laplacian(gray,cv.CV_32F)).reshape(gray.shape)
    gx = cv.Sobel(gray,cv.CV_32F,1,0).reshape(gray.shape)
    gy = cv.Sobel(gray,cv.CV_32F,0,1).reshape(gray.shape)
    gradient = np.hypot(gx,gy)/8
    blue,green,red = [small[:,:,i].astype(np.int16) for i in range(3)]
    vegetation = (green > blue + 13) & (green > red + 8) & (green >= 38) & (weight > 200)
    vegetation_votes = cv.boxFilter(vegetation.astype(np.float32),-1,(9,9),
                                   borderType=cv.BORDER_CONSTANT).reshape(gray.shape)
    vegetation_region = (vegetation_votes >= .50).astype(np.uint8)
    vegetation_region = cv.morphologyEx(vegetation_region,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    vegetation_region = cv.resize(vegetation_region,(w,h),interpolation=cv.INTER_NEAREST).reshape(h,w)>0
    exposure = (gray < 8) | (gray >= 250)
    block = 24
    rows = (gray.shape[0]+block-1)//block
    cols = (gray.shape[1]+block-1)//block
    tile_usable = np.zeros((rows,cols),bool)
    focus = np.zeros((rows,cols),np.float32)
    contrast = np.zeros_like(focus)
    obvious = np.zeros_like(tile_usable)
    for row in range(rows):
        for col in range(cols):
            region = np.s_[row*block:(row+1)*block,col*block:(col+1)*block]
            active = interior[region]>0
            if active.size < block*block/2 or active.mean() < .85:
                continue
            tile_usable[row,col] = True
            focus[row,col] = lap[region][active].mean()
            contrast[row,col] = gradient[region][active].mean()
            obvious[row,col] = exposure[region][active].mean() >= .85 or vegetation[region][active].mean() >= .68

    blurred = np.zeros_like(tile_usable)
    if tile_usable.sum() >= 12:
        baseline = tile_usable & ~obvious
        if baseline.any():
            baseline_focus = float(np.median(focus[baseline]))
            baseline_contrast = float(np.median(contrast[baseline]))
            # Low local contrast and low high-frequency content must agree.
            blurred = baseline & (focus < .28 * baseline_focus) & (contrast < .46 * baseline_contrast)
    likely_bad = obvious | blurred
    neighborhood = cv.boxFilter(likely_bad.astype(np.uint8), -1, (3,3), normalize=False,
                                borderType=cv.BORDER_CONSTANT).reshape(likely_bad.shape)
    rejected_tiles = likely_bad & (neighborhood >= 3)
    rejected = np.repeat(np.repeat(rejected_tiles,block,axis=0),block,axis=1)
    rejected = rejected[:gray.shape[0],:gray.shape[1]]
    rejected = cv.resize(rejected.astype(np.uint8),(w,h),interpolation=cv.INTER_NEAREST).reshape(h,w)>0
    unoccluded = ground & ~vegetation_region
    usable = unoccluded & ~rejected
    return usable, {"status":"automatic_candidate", "rejected_fragments_px":fragments,
                    "rejected_vegetation_px":int(np.count_nonzero(ground & vegetation_region)),
                    "rejected_quality_px":int(np.count_nonzero(unoccluded & rejected)),
                    "quality_tiles":int(rejected_tiles.sum())}


def manual_scope(path, coverage):
    """Rasterize Labelme road and exclude polygons on the original canvas."""
    labels = json.loads(path.read_text(encoding="utf-8-sig"))
    h,w = coverage.shape
    if (labels["imageHeight"],labels["imageWidth"]) != (h,w):
        raise ValueError("The Labelme JSON must use the full-resolution panorama dimensions.")
    keep = np.zeros((h,w),np.uint8)
    reject = np.zeros_like(keep)
    targets = {"road":keep,"exclude":reject}
    for shape in labels["shapes"]:
        name = shape["label"].strip().lower()
        if name not in targets or shape.get("shape_type") != "polygon":
            raise ValueError("Use only road and exclude polygon shapes in the crop annotation.")
        points = np.asarray(shape["points"],dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all()
                or np.any(points < 0) or np.any(points > [w-1,h-1])):
            raise ValueError(f"Invalid {name} polygon coordinates.")
        cv.fillPoly(targets[name],[np.rint(points).astype(np.int32)],1)
    usable = coverage & (keep>0) & (reject==0)
    return usable, {"status":"manual_polygons","labelme_file":str(path.resolve())}


def export_crop(image, session, destination, usable, mode, notes, registration_status=None):
    coverage = image[:,:,3] > 0
    if usable.shape != coverage.shape or np.any(usable & ~coverage):
        raise ValueError("Crop selection must be on the native covered canvas.")
    if not usable.any():
        raise ValueError("The crop retains no covered pixels.")
    x,y,w,h = cv.boundingRect(usable.astype(np.uint8))
    destination.mkdir(parents=True,exist_ok=False)
    write_binary(destination/MASK_NAME,usable)
    cropped = image[y:y+h,x:x+w].copy()
    cropped[~usable[y:y+h,x:x+w]] = 0
    write_image(destination/"cropped_panorama.png",cropped)
    # Keep a small review preview, while the mask and the crop stay at source scale.
    scale = min(1, 2100 / max(coverage.shape))
    preview_size = tuple(max(1,round(n*scale)) for n in coverage.shape[::-1])
    preview = cv.resize(image[:,:,:3],preview_size,interpolation=cv.INTER_AREA)
    excluded = cv.resize((coverage & ~usable).astype(np.uint8),preview_size,interpolation=cv.INTER_NEAREST)
    excluded = excluded.reshape(preview.shape[:2]) > 0
    preview[excluded] = (.45*preview[excluded]+.55*np.array([50,45,245])).astype(np.uint8)
    write_image(destination/"crop_review.jpg",preview)
    result = {"session":session,"mode":mode,"registration_status":registration_status,
              "canvas_size_px":list(coverage.shape[::-1]),"crop_origin_xy_px":[x,y],
              "crop_size_px":[w,h],"source_coverage_px":int(coverage.sum()),
              "usable_px":int(usable.sum()), **notes}
    (destination/"crop.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    return result


def crop_session(session, destination, manual_path=None):
    image, meta = read_panorama(session)
    coverage = image[:,:,3] > 0
    if manual_path is None:
        usable, notes = automatic_scope(image,coverage)
    else:
        usable, notes = manual_scope(manual_path,coverage)
    return export_crop(image,session,destination,usable,"manual" if manual_path else "auto",
                       notes,meta.get("registration_status"))


def crop_selection(image, meta, session, destination, mode, points):
    """Rasterize an editor selection in unscaled image coordinates and export an image."""
    h,w = image.shape[:2]
    points = np.asarray(points,dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
            or np.any(points < 0) or np.any(points > [w,h])):
        raise ValueError("裁剪点超出原图范围。")
    selected = np.zeros((h,w),np.uint8)
    if mode == "rectangle" and len(points) == 2:
        left,top = np.floor(points.min(axis=0)).astype(int)
        right,bottom = np.ceil(points.max(axis=0)).astype(int)
        if right <= left or bottom <= top:
            raise ValueError("请拖出有面积的矩形。")
        selected[top:bottom,left:right] = 1
    elif mode == "polygon" and len(points) >= 3:
        vertices = np.clip(np.rint(points),[0,0],[w-1,h-1]).astype(np.int32)
        if cv.contourArea(vertices) < 1:
            raise ValueError("请沿路缘画出有面积的多边形。")
        cv.fillPoly(selected,[vertices],1)
    else:
        raise ValueError("请选择一个矩形，或至少三个多边形顶点。")
    usable = (selected > 0) & (image[:,:,3] > 0)
    if not usable.any():
        raise ValueError("选区里没有可用的全景像素。")
    return export_crop(image,session,destination,usable,mode,
                       {"status":"editor_selection","selection_points_xy_px":points.tolist()},
                       meta.get("registration_status"))


def read_cropped_panorama(directory):
    """Open the standalone cropped PNG and its coordinate sidecar."""
    crop = json.loads((directory/"crop.json").read_text(encoding="utf8"))
    session = crop["session"]
    if not session or session in {".", ".."} or Path(session).name != session:
        raise ValueError("An outdoor crop session is required.")
    file = directory/"cropped_panorama.png"
    image = read_image(file)
    if image is None or image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit BGRA crop: {file}")
    size = list(image.shape[:2][::-1])
    x,y = crop["crop_origin_xy_px"]
    canvas_w,canvas_h = crop["canvas_size_px"]
    if (size != crop["crop_size_px"] or min(x,y) < 0
            or x+size[0] > canvas_w or y+size[1] > canvas_h):
        raise ValueError(f"Crop geometry does not match its sidecar: {file}")
    valid = image[:,:,3] > 0
    if not valid.any() or int(valid.sum()) != crop["usable_px"] or np.any(image[:,:,:3][~valid]):
        raise ValueError(f"Crop coverage or transparent exterior does not match export: {file}")
    return image,crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session",required=True, help="Outdoor session under converted")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--manual",type=Path,help="Full-resolution Labelme JSON with road and optional exclude polygons")
    args = parser.parse_args()
    cv.setNumThreads(2)
    print(json.dumps(crop_session(args.session,args.output,args.manual),indent=2))


if __name__ == "__main__":
    main()

"""Measure reviewed crack masks in native panorama pixels."""
import argparse
import csv
import json
from math import sqrt
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from panorama_crop.road_crop import MASK_NAME, PANORAMAS, read_binary, read_cropped_panorama, read_panorama, write_binary

FIELDS = (
    "crack_id","session","xmin_px","ymin_px","xmax_exclusive_px","ymax_exclusive_px",
    "length_px","median_width_px","p90_width_px","area_px2","width_samples","width_method",
    "endpoints","junction_pixels","touches_measurement_boundary",
)


def skeletonize(mask):
    """Zhang-Suen thinning with an explicit background border."""
    grid = np.pad(mask,1)
    while True:
        changed = False
        for first_pass in (True,False):
            center = grid[1:-1,1:-1]
            north, northeast, east, southeast, south, southwest, west, northwest = (
                grid[:-2,1:-1],grid[:-2,2:],grid[1:-1,2:],grid[2:,2:],
                grid[2:,1:-1],grid[2:,:-2],grid[1:-1,:-2],grid[:-2,:-2],
            )
            neighbors = (north,northeast,east,southeast,south,southwest,west,northwest)
            count = sum(n.astype(np.uint8) for n in neighbors)
            transitions = sum((~a & b).astype(np.uint8)
                              for a,b in zip(neighbors,neighbors[1:] + neighbors[:1]))
            if first_pass:
                keep = (north & east & south) | (east & south & west)
            else:
                keep = (north & east & west) | (north & south & west)
            remove = center & (count >= 2) & (count <= 6) & (transitions == 1) & ~keep
            changed |= bool(remove.any())
            center[remove] = False
        if not changed:
            return grid[1:-1,1:-1].copy()


def skeleton_graph(skeleton):
    """Count undirected edges once. Suppress a diagonal across an existing right angle."""
    degree = np.zeros(skeleton.shape,np.uint8)
    horizontal = skeleton[:,:-1] & skeleton[:,1:]
    vertical = skeleton[:-1] & skeleton[1:]
    down_right = (skeleton[:-1,:-1] & skeleton[1:,1:]
                  & ~skeleton[:-1,1:] & ~skeleton[1:,:-1])
    down_left = (skeleton[:-1,1:] & skeleton[1:,:-1]
                 & ~skeleton[:-1,:-1] & ~skeleton[1:,1:])
    degree[:,:-1] += horizontal
    degree[:,1:] += horizontal
    degree[:-1] += vertical
    degree[1:] += vertical
    degree[:-1,:-1] += down_right
    degree[1:,1:] += down_right
    degree[:-1,1:] += down_left
    degree[1:,:-1] += down_left
    length = horizontal.sum()+vertical.sum()+sqrt(2)*(down_right.sum()+down_left.sum())
    return float(length),degree


def ray_distances(mask, domain, centers, normals):
    """Interpolate the crossing of the 0.5 level at each visible mask edge."""
    distances = np.zeros(len(centers),float)
    visible = np.ones(len(centers),bool)
    remaining = np.arange(len(centers))
    prior = np.ones(len(centers),float)
    pixels = mask.astype(np.float32)
    domain = domain.astype(np.float32)
    step = .5
    for distance in np.arange(step, np.hypot(*mask.shape)+1, step):
        coords = centers[remaining]+distance*normals[remaining]
        values = map_coordinates(pixels,coords.T,order=1,mode="constant",cval=0)
        crossed = values < .5
        finished = remaining[crossed]
        if len(finished):
            prev = prior[finished]
            offset = step*(prev-.5)/(prev-values[crossed])
            distances[finished] = distance-step+offset
            inside = map_coordinates(domain,coords[crossed].T,order=1,mode="constant",cval=0)
            visible[finished] = inside >= .5
        remaining = remaining[~crossed]
        if not len(remaining):
            break
        prior[remaining] = values[~crossed]
    return distances,visible


def widths(mask, skeleton, degree, domain):
    junctions = (degree>2).astype(np.uint8)
    nearby = cv.dilate(junctions,np.ones((9,9),np.uint8)).reshape(mask.shape)>0
    centers = []
    normals = []
    for y,x in np.argwhere(skeleton & (degree==2) & ~nearby):
        y0,x0 = max(y-4,0),max(x-4,0)
        offsets = np.argwhere(skeleton[y0:y+5,x0:x+5])+[y0-y,x0-x]
        if len(offsets)<3:
            continue
        offsets = offsets-np.mean(offsets,axis=0)
        values,vectors = np.linalg.eigh(offsets.T@offsets)
        if values[-1] < 2*values[0]:
            continue
        centers.append([y,x])
        normals.append(vectors[:,0])
    if centers:
        centers,normals = np.asarray(centers),np.asarray(normals)
        forward,a = ray_distances(mask,domain,centers,normals)
        backward,b = ray_distances(mask,domain,centers,-normals)
        values = (forward+backward)[a & b]
        if len(values):
            return float(np.median(values)),float(np.percentile(values,90)),len(values),"local_normal"
    # Isolated or junction-only components still receive a marked pixel-scale estimate.
    distance = distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    values = np.maximum(1,2*distance[skeleton]-1)
    return float(np.median(values)),float(np.percentile(values,90)),0,"distance_estimate"


def measure_components(mask, domain, session):
    """Measure 8-connected visible components in the panorama coordinate frame."""
    if mask.shape != domain.shape or np.any(mask & ~domain):
        raise ValueError("The crack mask must lie inside the same-size measurement domain.")
    rows = []
    skeleton_map = np.zeros_like(mask)
    if not mask.any():
        return rows,skeleton_map
    x0,y0,w,h = cv.boundingRect(mask.astype(np.uint8))
    extent = np.s_[y0:y0+h,x0:x0+w]
    count,labels,stats,_ = cv.connectedComponentsWithStats(mask[extent].astype(np.uint8),connectivity=8)
    boundary = cv.erode(domain.astype(np.uint8),np.ones((3,3),np.uint8),
                        borderType=cv.BORDER_CONSTANT,borderValue=0).reshape(domain.shape)==0
    for label in range(1,count):
        x,y,w,h,area = (int(v) for v in stats[label])
        region = np.s_[y:y+h,x:x+w]
        coords = np.s_[y0+y:y0+y+h,x0+x:x0+x+w]
        shape = labels[region]==label
        skeleton = skeletonize(shape)
        if not skeleton.any():
            interior = distance_transform_edt(np.pad(shape,1))[1:-1,1:-1]
            skeleton[np.unravel_index(interior.argmax(),shape.shape)] = True
        skeleton_map[coords] |= skeleton
        length,degree = skeleton_graph(skeleton)
        global_x,global_y = x0+x,y0+y
        # Surround the component box with valid context for subpixel boundary checks.
        left,top = max(0,global_x-1),max(0,global_y-1)
        width_domain = domain[top:global_y+h+1,left:global_x+w+1]
        pad_top,pad_left = int(global_y==0),int(global_x==0)
        width_domain = np.pad(width_domain,((pad_top,h+2-width_domain.shape[0]-pad_top),
                                           (pad_left,w+2-width_domain.shape[1]-pad_left)))
        med,p90,number,method = widths(np.pad(shape,1),np.pad(skeleton,1),np.pad(degree,1),width_domain)
        rows.append(dict(crack_id=f"{session}_{label:03d}",session=session,
                         xmin_px=global_x,ymin_px=global_y,
                         xmax_exclusive_px=global_x+w,ymax_exclusive_px=global_y+h,
                         length_px=round(length,3),median_width_px=round(med,3),
                         p90_width_px=round(p90,3),area_px2=area,width_samples=number,width_method=method,
                         endpoints=int((degree==1).sum()),junction_pixels=int((degree>2).sum()),
                         touches_measurement_boundary=bool(np.any(shape & boundary[coords]))))
    return rows,skeleton_map


def write_report(destination, rows, notes):
    with (destination/"cracks.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {"units":{"length":"px","width":"px","area":"px^2"},
              "basis":"one 8-connected component per row; length includes branches",
              "crack_count":len(rows),"cracks":rows,**notes}
    (destination/"measurements.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")


def measure_dataset(source, crop_root, output):
    records = json.loads((source/"manifest.json").read_text(encoding="utf8"))
    grouped = {}
    for record in records:
        session = record["source"]
        xy = record.get("geometry",{}).get("global_xy") or record.get("global_xy")
        if (xy is not None and session and session not in {".", ".."} and Path(session).name == session
                and (PANORAMAS/session/"panorama.png").is_file()):
            grouped.setdefault(session,[]).append((record,xy))
    if not grouped:
        raise ValueError("No outdoor panorama reference masks with global coordinates.")
    output.mkdir(parents=True,exist_ok=False)
    all_rows = []
    sources = {}
    for session,samples in sorted(grouped.items()):
        image,_ = read_panorama(session)
        covered = image[:,:,3]>0
        del image
        scope = read_binary(crop_root/session/MASK_NAME,covered.shape) & covered
        reviewed = np.zeros_like(scope)
        foreground = np.zeros_like(scope)
        for row,(x,y) in samples:
            reference = read_binary(source/"reference_masks"/row["split"]/(row["name"]+".png"))
            h,w = reference.shape
            if min(x,y)<0 or x+w>scope.shape[1] or y+h>scope.shape[0]:
                raise ValueError(f"Reference region out of bounds: {row['name']}")
            region = np.s_[y:y+h,x:x+w]
            reviewed[region] = True
            foreground[region] |= reference
        domain = reviewed & scope
        measured = foreground & domain
        rows,skeleton = measure_components(measured,domain,session)
        all_rows.extend(rows)
        info = {"reference_regions":[r["name"] for r,_ in samples],
                "reviewed_usable_px":int(domain.sum()),
                "excluded_reference_crack_px":int((foreground & ~domain).sum()),
                "measured_crack_px":int(measured.sum()),"crack_count":len(rows)}
        sources[session] = info
        folder = output/session
        folder.mkdir()
        write_binary(folder/"reviewed_crack_mask.png",measured)
        write_binary(folder/"measurement_domain.png",domain)
        write_binary(folder/"skeleton.png",skeleton)
        print(session,len(rows),"components",info["excluded_reference_crack_px"],"crack pixels outside crop",flush=True)
    write_report(output,all_rows,{"dataset":str(source.resolve()),"crop_root":str(crop_root.resolve()),"sessions":sources})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--mask",type=Path,help="Reviewed single-channel panorama mask")
    sources.add_argument("--dataset",type=Path,help="Dataset with a manifest and reviewed panorama reference masks")
    parser.add_argument("--road-mask",type=Path,help="Full-size road mask for a single panorama")
    parser.add_argument("--crop-dir",type=Path,help="Cropped PNG and crop.json for a crop-local reviewed mask")
    parser.add_argument("--centerline",type=Path,help="JSON array of crop-local road centerline points")
    parser.add_argument("--reviewed-area",type=Path,help="Optional same-size binary review coverage for a single panorama")
    parser.add_argument("--crop-root",type=Path,help="Parent directory of per-session crops for dataset mode")
    parser.add_argument("--session",help="Session ID for a single panorama")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.centerline and not args.crop_dir:
        parser.error("--centerline requires --crop-dir.")
    cv.setNumThreads(2)
    if args.dataset:
        if not args.crop_root or args.crop_dir or args.road_mask or args.reviewed_area or args.session:
            parser.error("--dataset requires --crop-root and --output.")
        measure_dataset(args.dataset,args.crop_root,args.output)
        return
    if args.crop_root:
        parser.error("--crop-root requires --dataset.")
    if args.crop_dir:
        if args.road_mask or args.session:
            parser.error("A crop supplies the session and road coverage.")
        image,crop = read_cropped_panorama(args.crop_dir)
        session = crop["session"]
        domain = image[:,:,3]>0
        x,y = crop["crop_origin_xy_px"]
        notes = {"crop_dir":str(args.crop_dir.resolve()),"crop_origin_xy_px":[x,y],
                 "mask_coordinates":"crop_local","table_coordinates":"full_panorama"}
    else:
        if not args.road_mask or not args.session:
            parser.error("--mask requires --crop-dir or both --road-mask and --session.")
        session = args.session
        image,_ = read_panorama(session)
        covered = image[:,:,3]>0
        domain = read_binary(args.road_mask,covered.shape)&covered
        x,y = 0,0
        notes = {"road_mask":str(args.road_mask.resolve()),"mask_coordinates":"full_panorama",
                 "table_coordinates":"full_panorama"}
    if args.reviewed_area:
        domain &= read_binary(args.reviewed_area,domain.shape)
    foreground = read_binary(args.mask,domain.shape)
    mask = foreground&domain
    rows,skeleton = measure_components(mask,domain,session)
    for row in rows:
        row["xmin_px"] += x
        row["xmax_exclusive_px"] += x
        row["ymin_px"] += y
        row["ymax_exclusive_px"] += y
    args.output.mkdir(parents=True,exist_ok=False)
    write_binary(args.output/"reviewed_crack_mask.png",mask)
    write_binary(args.output/"measurement_domain.png",domain)
    write_binary(args.output/"skeleton.png",skeleton)
    write_report(args.output,rows,{"session":session,"source_mask":str(args.mask.resolve()),
                 "excluded_crack_px":int((foreground&~domain).sum()),**notes})
    if args.crop_dir:
        from distress_analysis.typing.classify import classify
        line = json.loads(args.centerline.read_text(encoding="utf8")) if args.centerline else []
        classify(args.output,line)


if __name__ == "__main__":
    main()

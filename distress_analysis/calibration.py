"""Two-point scale tied to a specific crop, with pixel measurements preserved."""

from math import dist, isfinite


def scale_from_points(points, distance_mm, valid):
    if len(points) != 2 or any(len(point) != 2 or any(type(n) is not int for n in point)
                               for point in points):
        raise ValueError("请选择两个位于裁剪图上的标定点。")
    h, w = valid.shape
    if any(not (0 <= x < w and 0 <= y < h and valid[y, x]) for x, y in points):
        raise ValueError("两个标定点都必须位于有效路面。")
    span = dist(*points)
    if span <= 0 or not isfinite(distance_mm) or distance_mm <= 0:
        raise ValueError("标定点须分开，实测距离须为正数。")
    return {"points_crop_xy": points, "distance_mm": distance_mm, "distance_px": span,
            "mm_per_px": distance_mm / span, "method": "two_point", "status": "local_estimate"}

"""CUDA morphology shared by the active panorama detector and fusion comparisons."""


def dilate_square(mask, radius, outside=False):
    """Square dilation by shifted boolean copies. The tensor stays on CUDA."""
    for axis in (0, 1):
        reached = 0
        while reached < radius:
            # Keep each shift within the offsets that can be reached without
            # moving past a canvas edge and then back into the canvas.
            step = min(reached + 1, radius - reached)
            if axis == 0:
                original = mask
            else:
                original = mask.T
            # In ordinary masks exterior pixels are clear. Outside=True is
            # used for the inverse mask during erosion.
            expanded = original.clone()
            expanded[step:] |= original[:-step]
            expanded[:-step] |= original[step:]
            if outside:
                expanded[:step] = True
                expanded[-step:] = True
            mask = expanded if axis == 0 else expanded.T
            reached += step
    return mask


def narrow_regions(mask, open_radius):
    """Remove pixels retained by a square opening, keeping the narrower structures."""
    eroded = ~dilate_square(~mask, open_radius, outside=True)
    return mask & ~dilate_square(eroded, open_radius)


def supplement_panorama(primary, legacy, radius, open_radius):
    """Return only newly supported pixels in the neighborhood of the primary mask."""
    if not primary.is_cuda or not legacy.is_cuda:
        raise RuntimeError("Panorama mask fusion requires CUDA.")
    narrowed = narrow_regions(legacy, open_radius)
    nearby = dilate_square(primary, radius)
    return narrowed & nearby & ~primary

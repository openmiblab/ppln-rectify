from math import ceil

from PIL import Image
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import colormaps

def volume_to_mosaic(
        data: np.ndarray,
        axis: int = 2,
        fill_value: int = 0,
        target_ratio = 16.0 / 9.0,
        save_as = None,
        clip = None,
        overlay: np.ndarray=None,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> np.ndarray:

    """
    Turn a 3D volume into a 2D mosaic that best matches 16:9 aspect ratio.

    Parameters
    ----------
    data : np.ndarray
        3D numpy array.
    fill_value : int, optional
        Pixel value (0-255) to use for padded (empty) tiles if n_slices does not fill grid.
    target_ratio: float
        Width-to-hight ratio of the moisaic

    Returns
    -------
    np.ndarray
        2D numpy array.
    """

    if data.ndim != 3:
        raise ValueError(f"Expected 3D image (or 4D with vol), got shape {data.shape}")

    if overlay is not None and overlay.shape != data.shape:
        raise ValueError("Overlay array must have the same shape as the data")
    
    data = data.swapaxes(0,1)
    if overlay is not None:
        overlay = overlay.swapaxes(0,1)

    # reorder so slices are along axis 0 for convenience
    if axis != 0:
        data = np.moveaxis(data, axis, 0)  # now data.shape = (nslices, H, W)
        if overlay is not None:
            overlay = np.moveaxis(overlay, axis, 0)

    n_slices, H, W = data.shape

    # --- choose grid (cols x rows) to best match 16:9 ---
    # each tile aspect = W/H. mosaic ratio = (cols * W) / (rows * H) = (cols/rows) * (W/H)
    # so desired cols/rows = target_ratio * (H/W)
    desired_cr = target_ratio * (H / W)
    best = None  # (error, cols, rows)
    for cols in range(1, n_slices + 1):
        rows = ceil(n_slices / cols)
        cr = cols / rows
        err = abs(cr - desired_cr)
        if best is None or err < best[0]:
            best = (err, cols, rows)
    _, cols, rows = best

    # --- create canvas for tiles (before final resize) ---
    tile_w, tile_h = W, H
    canvas_w = cols * tile_w
    canvas_h = rows * tile_h
    canvas = np.full((canvas_h, canvas_w), fill_value, dtype=data.dtype)
    if overlay is not None:
        canvas_overlay = np.full((canvas_h, canvas_w), 0, dtype=data.dtype)

    # fill tiles row-major
    slice_idx = 0
    for r in range(rows):
        for c in range(cols):
            if slice_idx < n_slices:
                tile = data[slice_idx]
                y0 = r * tile_h
                x0 = c * tile_w
                canvas[y0:y0 + tile_h, x0:x0 + tile_w] = tile
                if overlay is not None:
                    canvas_overlay[y0:y0 + tile_h, x0:x0 + tile_w] = overlay[slice_idx]
            slice_idx += 1

    if clip is not None:
        canvas = np.clip(canvas, clip[0], clip[1])

    if save_as is not None:
        # canvas_norm = (canvas - canvas.min()) / (canvas.max() - canvas.min())
        # canvas = (canvas_norm * 255).astype(np.uint8)
        # Image.fromarray(canvas).save(save_as)

        _save_with_color_scale(
            canvas,
            save_as,
            canvas_overlay,
            color_scale="inferno",
            alpha = 0.45,
            vmin = vmin,
            vmax = vmax,
            threshold = None,
        )

    return canvas




def _apply_color_scale(
    values: np.ndarray,
    color_scale,
    vmin: float | None = None,
    vmax: float | None = None,
) -> np.ndarray:
    """Map a 2D array to (H, W, 3) float32 RGB in 0..255 using an existing color scale."""
    arr = np.asarray(values, dtype=np.float32)
    lo = float(arr.min()) if vmin is None else float(vmin)
    hi = float(arr.max()) if vmax is None else float(vmax)
    span = hi - lo

    t = np.zeros_like(arr, dtype=np.float32) if span == 0 else np.clip((arr - lo) / span, 0.0, 1.0)

    # Case A: Custom stops [(pos, (r, g, b)), ...]
    if isinstance(color_scale, (list, tuple)) and len(color_scale) > 0 and isinstance(color_scale[0], (list, tuple)):
        stops = sorted(color_scale, key=lambda s: s[0])
        xs = np.array([s[0] for s in stops], dtype=np.float32)
        rgbs = np.array([s[1] for s in stops], dtype=np.float32)
        if rgbs.max() <= 1.0:
            rgbs = rgbs * 255.0

        # If stops aren't already in 0..1, normalize them with lo/hi
        if xs.max() > 1.0 or xs.min() < 0.0:
            query = np.clip(arr, lo, hi) if span != 0 else np.full_like(arr, lo)
        else:
            query = t

        channels = [np.interp(query, xs, rgbs[:, c]) for c in range(3)]
        return np.stack(channels, axis=-1)

    # Case B: Matplotlib Colormap object or registered name (e.g. "plasma", "magma", "coolwarm")
    cmap = colormaps[color_scale] if isinstance(color_scale, str) else color_scale
    rgba = cmap(t)  # (H, W, 4) in 0..1
    return (rgba[..., :3] * 255.0).astype(np.float32)


def _save_with_color_scale(
    canvas: np.ndarray,
    save_as: str,
    overlay: np.ndarray | None = None,
    color_scale="inferno",
    alpha: float = 0.45,
    vmin: float | None = None,
    vmax: float | None = None,
    threshold: float | None = None,
):
    denom = canvas.max() - canvas.min()
    canvas_norm = np.zeros_like(canvas, dtype=np.float32) if denom == 0 else (canvas - canvas.min()) / denom
    base_u8 = (canvas_norm * 255).astype(np.uint8)
    base_rgb = (
        np.stack([base_u8] * 3, axis=-1).astype(np.float32)
        if base_u8.ndim == 2
        else base_u8[..., :3].astype(np.float32)
    )

    if overlay is not None:
        ov = np.asarray(overlay, dtype=np.float32)
        if ov.ndim == 3:
            ov = ov[..., 0]

        ov_rgb = _apply_color_scale(ov, color_scale=color_scale, vmin=vmin, vmax=vmax)
        mask = np.ones(ov.shape, dtype=bool) if threshold is None else (ov > threshold)
        strength = np.where(mask[..., None], alpha, 0.0).astype(np.float32)

        out = base_rgb * (1.0 - strength) + ov_rgb * strength
        result = np.clip(out, 0, 255).astype(np.uint8)
    else:
        result = base_rgb.astype(np.uint8)

    Image.fromarray(result).save(save_as)
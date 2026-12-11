"""Normalize a single sketch to the training image and HOG representation."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from skimage.feature import hog

# Differences of 15 or less are treated as background/compression noise.
MIN_CONTRAST = 15
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(7, 7),
                  cells_per_block=(2, 2), block_norm="L2-Hys")


def edge_bars(gray):
    """Mask solid dark bands on a light page's edges (letterbox bars, table edges)."""
    bars = np.zeros(gray.shape, bool)
    paper = np.percentile(gray, 75)
    if paper < 128:  # a dark page, not a light page with bars
        return bars
    dark = gray < paper - 60
    for turns in range(4):
        side, out = np.rot90(dark, turns), np.rot90(bars, turns)  # out is a view
        solid = side.mean(axis=1) > .9
        depth = 0 if solid.all() else int(np.argmin(solid))
        # Thin lines may be part of a drawing; very deep bands are not a margin.
        if max(3, len(solid) // 50) <= depth <= len(solid) // 4:
            out[:depth + 2] = True  # +2 covers the blurred boundary
    return bars


class InvalidImageError(ValueError):
    """The supplied image cannot be decoded or has an unsupported format."""


def _image(source):
    try:
        if isinstance(source, np.ndarray):
            if source.dtype != np.uint8 or not (source.ndim == 2 or
                    (source.ndim == 3 and source.shape[2] in (3, 4))):
                raise InvalidImageError("Expected a uint8 grayscale, RGB or RGBA array")
            image = Image.fromarray(source.copy())
        elif isinstance(source, Image.Image):
            image = source.copy()
        else:
            with Image.open(source) as opened:
                image = opened.copy()
        return ImageOps.exif_transpose(image)
    except FileNotFoundError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, TypeError, AttributeError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"Invalid image: {exc}") from exc


def foreground(source):
    """Return transposed image, grayscale, background and ink mask."""
    image = _image(source)
    if image.width == 0 or image.height == 0:
        raise InvalidImageError("Invalid image: empty dimensions")
    if image.mode not in ('1', 'L', 'LA', 'RGB', 'RGBA', 'P', 'I', 'I;16', 'I;16B', 'I;16L'):
        raise InvalidImageError(f"Unsupported image mode: {image.mode}")
    if image.mode.startswith('I;16') or image.mode == 'I':
        a = np.asarray(image, dtype=np.float64)
        image = Image.fromarray(np.clip(a / 257.0, 0, 255).astype(np.uint8))
    rgba = np.asarray(image.convert('RGBA'), dtype=np.uint8)
    alpha = rgba[..., 3].astype(np.float32) / 255
    if not np.any(alpha):
        return image, None, None, None
    rgb = rgba[..., :3].astype(np.float32)
    white = np.uint8(np.rint(rgb * alpha[..., None] + 255 * (1 - alpha[..., None])))
    gray = np.asarray(Image.fromarray(white).convert('L'))
    # White strokes on transparency disappear against white; use a black backdrop.
    if np.any(alpha < 1) and gray.max() - int(gray.min()) <= MIN_CONTRAST:
        black = np.uint8(np.rint(rgb * alpha[..., None]))
        gray = np.asarray(Image.fromarray(black).convert('L'))
    bars = edge_bars(gray)
    if bars.any():
        gray = gray.copy()
        gray[bars] = int(np.percentile(gray, 75))
    inner = gray[np.ix_((~bars).any(axis=1), (~bars).any(axis=0))]
    border = np.concatenate((inner[0], inner[-1], inner[:, 0], inner[:, -1]))
    background = int(np.median(border))
    # Invert only light-on-dark drawings. A dim photo of paper also has a dark
    # border, but its marks are darker than the paper, not lighter.
    levels = gray.astype(np.int16)
    if background < 128 and (np.count_nonzero(levels > background + MIN_CONTRAST)
                             >= np.count_nonzero(levels < background - MIN_CONTRAST)):
        gray = 255 - gray
        background = 255 - background
    ink = gray.astype(np.int16) < background - MIN_CONTRAST
    # On a coloured picture keep the dark outlines, not the crayon or paint fill.
    value, low = rgba[..., :3].max(axis=2), rgba[..., :3].min(axis=2)
    if np.mean((value.astype(np.int16) - low > 40) & (alpha > 0)) > .3:
        outlines = ink & (value < 110) & ~bars
        if outlines.mean() > .005:
            ink = outlines
    return image, gray, background, ink & ~bars


def prepare_image(source, trace=None):
    """Return a 28x28 uint8 image, or None if no visible ink is present."""
    image, gray, background, ink = foreground(source)
    if trace is not None:
        trace.update(image=image, mask=ink, bounds=None, crop=None, prepared=None, unchanged=False)
    if ink is None or not ink.any():
        return None
    # Already prepared (in any colour mode or polarity): do not resample again.
    if gray.shape == (28, 28) and background == 255 and (
            np.all(gray[:4] == 255) and np.all(gray[-4:] == 255) and
            np.all(gray[:, :4] == 255) and np.all(gray[:, -4:] == 255)):
        if trace is not None:
            trace.update(unchanged=True, prepared=gray.copy())
        return gray.copy()
    # Normalize a light background to white, retaining relative ink contrast.
    normalized = np.clip(gray.astype(np.int16) + (255 - background), 0, 255).astype(np.uint8)
    normalized[~ink] = 255
    ys, xs = np.nonzero(ink)
    # Training padded by 2 px around stroke centres on a ~256 px drawing; the ink
    # bounds already include about 1 px of that. Scale with the drawing, not the canvas.
    padding = max(1, round(int(max(np.ptp(xs), np.ptp(ys))) / 256))
    left, top = int(xs.min()) - padding, int(ys.min()) - padding
    right, bottom = int(xs.max()) + padding + 1, int(ys.max()) + padding + 1
    crop = Image.new('L', (right - left, bottom - top), 255)
    crop.paste(Image.fromarray(normalized), (-left, -top))
    if trace is not None:
        trace.update(bounds=(left, top, right, bottom), crop=crop.copy())
    if max(crop.size) > 20:
        crop.thumbnail((20, 20), Image.Resampling.LANCZOS)
    else:
        scale = 20 / max(crop.size)
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)
    result = Image.new('L', (28, 28), 255)
    result.paste(crop, ((28 - crop.width) // 2, (28 - crop.height) // 2))
    prepared = np.asarray(result).copy()
    if trace is not None:
        trace["prepared"] = prepared.copy()
    return prepared


def hog_features(image):
    return hog(image.astype(np.float32) / 255.0, **HOG_PARAMS).astype(np.float32)


def hog_visualization(image, size=280):
    """Return the classifier's feature row and a line drawing of those same values.

    The 28x28 image has 4x4 cells. Each cell appears in up to four 2x2 blocks, so
    its block-normalised values are averaged. Lines follow skimage's convention:
    they run along the edge, perpendicular to the gradient.
    """
    features = hog_features(image)
    bins = HOG_PARAMS["orientations"]
    blocks = features.reshape(3, 3, 2, 2, bins)
    cells, counts = np.zeros((4, 4, bins)), np.zeros((4, 4, 1))
    for row in range(3):
        for column in range(3):
            cells[row:row + 2, column:column + 2] += blocks[row, column]
            counts[row:row + 2, column:column + 2] += 1
    cells /= counts
    canvas = Image.new('L', (size, size), 0)
    draw = ImageDraw.Draw(canvas)
    step = size / 4
    angles = np.pi * (np.arange(bins) + .5) / bins
    peak = cells.max()
    for row in range(4):
        for column in range(4):
            x, y = (column + .5) * step, (row + .5) * step
            # Weakest first, so strong directions stay on top.
            for i in np.argsort(cells[row, column]):
                level = int(round(255 * cells[row, column, i] / peak)) if peak > 0 else 0
                if level:
                    dx, dy = .45 * step * np.sin(angles[i]), .45 * step * np.cos(angles[i])
                    draw.line((x + dx, y - dy, x - dx, y + dy), fill=level, width=3)
    for i in range(1, 4):
        draw.line((i * step, 0, i * step, size), fill=60)
        draw.line((0, i * step, size, i * step), fill=60)
    return features, np.asarray(canvas)

"""Normalize a single sketch to the training image and HOG representation."""
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import hog

# Differences of 15 or less are treated as background/compression noise.
MIN_CONTRAST = 15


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
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = int(np.median(border))
    if background < 128:
        gray = 255 - gray
        background = 255 - background
    ink = gray.astype(np.int16) < background - MIN_CONTRAST
    return image, gray, background, ink


def prepare_image(source):
    """Return a 28x28 uint8 image, or None if no visible ink is present."""
    image, gray, background, ink = foreground(source)
    if ink is None or not ink.any():
        return None
    # Already prepared (in any colour mode or polarity): do not resample again.
    if gray.shape == (28, 28) and background == 255 and (
            np.all(gray[:4] == 255) and np.all(gray[-4:] == 255) and
            np.all(gray[:, :4] == 255) and np.all(gray[:, -4:] == 255)):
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
    if max(crop.size) > 20:
        crop.thumbnail((20, 20), Image.Resampling.LANCZOS)
    else:
        scale = 20 / max(crop.size)
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)
    result = Image.new('L', (28, 28), 255)
    result.paste(crop, ((28 - crop.width) // 2, (28 - crop.height) // 2))
    return np.asarray(result).copy()


def hog_features(image):
    return hog(image.astype(np.float32) / 255.0, orientations=9,
               pixels_per_cell=(7, 7), cells_per_block=(2, 2),
               block_norm='L2-Hys').astype(np.float32)

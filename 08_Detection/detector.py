"""Classical connected-component sketch detection."""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_Classification'))
from preprocessing import foreground, prepare_image, hog_features
from inference import classify_features, load_model


# A box-based group is split again when its strokes show two or more comparably
# large, separate sketches. Pixel values apply to pages up to 1200 px on the
# longer side and grow with larger pages. Chosen on development scenes only.
SPLIT_GAP = 16        # ink closer than this is never separated
SPLIT_MIN_SIZE = 60   # shortest longer side of a cluster that may stand alone
SPLIT_RATIO = .65     # and its size relative to the largest cluster
NESTED_RATIO = .6     # an enclosed part is at most this fraction of its sketch
INSIDE_HULL = .3      # share of its ink inside the sketch's convex hull
MAX_PARTS = 300       # very noisy groups are left as they are


def size(c):
    return max(c[2]-c[0], c[3]-c[1])


def box_gap(a, b):
    dx = max(0, a[0]-b[2], b[0]-a[2]); dy = max(0, a[1]-b[3], b[1]-a[3])
    return (dx*dx + dy*dy) ** .5


def join(a, b):
    a[:4] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
    a[4] += b[4]; a[5].extend(b[5])


def merge_enclosed(labels, parts):
    """Join smaller parts lying in a larger part's convex hull (eyes, windows)."""
    def pixels(c):
        return np.isin(labels[c[1]:c[3], c[0]:c[2]], c[5])
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(parts):
            hull = None
            for j in range(len(parts)-1, i, -1):
                b = parts[j]
                if size(b) > NESTED_RATIO * size(a) or box_gap(a, b) > 0:
                    continue
                if hull is None:
                    y, x = np.nonzero(pixels(a))
                    hull = np.zeros(labels.shape, np.uint8)
                    cv2.fillConvexPoly(hull, cv2.convexHull(np.c_[x+a[0], y+a[1]].astype(np.int32)), 1)
                if hull[b[1]:b[3], b[0]:b[2]][pixels(b)].mean() >= INSIDE_HULL:
                    join(a, b); del parts[j]; changed = True


def split_group(labels, group, scale):
    """Split one group by actual stroke geometry; return it unchanged if unsure."""
    left, top, right, bottom = group[:4]
    mask = np.isin(labels[top:bottom, left:right], group[5]).astype(np.uint8)
    n, local, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n - 1 > MAX_PARTS:
        return [group]
    # Dilating the ink links strokes only where real pixels are near each other.
    reach = round(SPLIT_GAP * scale) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))
    blobs = cv2.connectedComponents(cv2.dilate(np.pad(mask, reach), kernel), 8)[1][reach:-reach, reach:-reach]
    blob_of = np.zeros(n, np.int32)
    blob_of[local[mask > 0]] = blobs[mask > 0]
    # Map each local component back to its page-wide label.
    page_id = np.zeros(n, np.int32)
    page_id[local[mask > 0]] = labels[top:bottom, left:right][mask > 0]
    clusters = {}
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        part = [x, y, x+w, y+h, area, [i]]
        key = int(blob_of[i])
        if key in clusters: join(clusters[key], part)
        else: clusters[key] = part
    parts = sorted(clusters.values(), key=lambda c: (-size(c), c[1], c[0]))
    merge_enclosed(local, parts)
    needed = max(SPLIT_MIN_SIZE * scale, SPLIT_RATIO * max(map(size, parts)))
    major = [c for c in parts if size(c) >= needed]
    if len(major) < 2:
        return [group]
    for part in parts:
        if size(part) < needed:
            join(min(major, key=lambda c: box_gap(c, part)), part)
    return [[c[0]+left, c[1]+top, c[2]+left, c[3]+top, c[4], [int(page_id[i]) for i in c[5]]] for c in major]


def drop_marks(ink):
    """Remove captions, watermarks and specks that lie away from every large drawing."""
    reach = max(3, max(ink.shape) // 50)
    grown = cv2.dilate(ink.astype(np.uint8), np.ones((reach, reach), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grown, 8)
    if count <= 2:
        return ink
    boxes = stats[1:, :4].astype(np.float64)  # x, y, width, height
    # Measure the ink itself, not its dilated outline.
    boxes[:, 0:2] += reach // 2
    boxes[:, 2:] = np.maximum(1, boxes[:, 2:] - (reach - 1))
    sizes = boxes[:, 2:].max(axis=1)
    largest = sizes.max()
    # A long caption is wide enough to look large; it must not protect itself.
    large = boxes[(sizes >= .4 * largest) & (boxes[:, 2] <= 5 * boxes[:, 3])]
    keep = np.zeros(count, bool)
    for i, (x, y, w, h) in enumerate(boxes):
        cx, cy = x + w / 2, y + h / 2
        inside = any(a <= cx <= a + c and b <= cy <= b + d for a, b, c, d in large)
        text_line = h < .12 * largest and w > 2.5 * h
        keep[i + 1] = inside or not (sizes[i] < .15 * largest or text_line)
    return ink & keep[labels]


def groups(mask):
    mask = mask.astype(np.uint8).copy()
    h, w = mask.shape
    # Remove only long strokes close to a page edge, including rectangular frames.
    for horizontal in (True, False):
        length = w if horizontal else h
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(length * .75)), 1) if horizontal else (1, max(3, int(length * .75))))
        lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        edge = np.zeros_like(mask)
        if horizontal:
            edge[:max(2, h // 30)] = 1; edge[-max(2, h // 30):] = 1
        else:
            edge[:, :max(2, w // 30)] = 1; edge[:, -max(2, w // 30):] = 1
        mask[lines.astype(bool) & edge.astype(bool)] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    # Single- and two-pixel components are retained for later attachment, but
    # cannot start an object. This prevents salt noise from dominating merging.
    components = []
    small = []
    for i in range(1, n):
        x, y, cw, ch, area = (int(v) for v in stats[i])
        component = [x, y, x+cw, y+ch, area, [i]]
        (small if area <= 2 else components).append(component)

    # Union all nearby boxes in each pass, then repeat because a merged box
    # may contain or approach another component. Chunking bounds memory.
    while len(components) > 1:
        boxes = np.asarray([c[:4] for c in components])
        sizes = np.maximum(boxes[:, 2]-boxes[:, 0], boxes[:, 3]-boxes[:, 1])
        parent = list(range(len(components)))
        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        merged = False
        for start in range(0, len(boxes), 256):
            a = boxes[start:start+256]
            dx = np.maximum(0, np.maximum(a[:, None, 0]-boxes[None, :, 2], boxes[None, :, 0]-a[:, None, 2]))
            dy = np.maximum(0, np.maximum(a[:, None, 1]-boxes[None, :, 3], boxes[None, :, 1]-a[:, None, 3]))
            gap = np.minimum(4, np.maximum(3, np.maximum(sizes[start:start+256, None], sizes[None, :]) * .12))
            rows, cols = np.nonzero(dx*dx + dy*dy <= gap*gap)
            for row, j in zip(rows.tolist(), cols.tolist()):
                i = start + row
                if i >= j: continue
                ri, rj = root(i), root(j)
                if ri != rj:
                    parent[rj] = ri
                    merged = True
        if not merged: break
        combined = {}
        for i, c in enumerate(components):
            key = root(i)
            if key not in combined:
                combined[key] = c.copy(); combined[key][5] = c[5].copy()
            else:
                a = combined[key]
                a[:4] = [min(a[0],c[0]),min(a[1],c[1]),max(a[2],c[2]),max(a[3],c[3])]
                a[4] += c[4]; a[5].extend(c[5])
        components = list(combined.values())

    # Attach tiny details within or near a substantial group; isolated noise
    # never initiates an object. Preserve their original labels for isolation.
    if components and small:
        boxes = np.asarray([c[:4] for c in components])
        for c in small:
            dx = np.maximum(0, np.maximum(c[0]-boxes[:, 2], boxes[:, 0]-c[2]))
            dy = np.maximum(0, np.maximum(c[1]-boxes[:, 3], boxes[:, 1]-c[3]))
            candidates = np.flatnonzero(dx*dx + dy*dy <= 16)
            if len(candidates):
                j = int(candidates[np.argmin(dx[candidates]**2 + dy[candidates]**2)])
                a = components[j]
                a[:4] = [min(a[0],c[0]),min(a[1],c[1]),max(a[2],c[2]),max(a[3],c[3])]
                a[4] += c[4]; a[5].extend(c[5])
    scale = max(1, max(h, w) / 1200)
    components = [part for c in components for part in split_group(labels, c, scale)]
    minimum = max(5, max(h, w) * .02)
    return labels, [c for c in components if c[4] >= 8 and max(c[2]-c[0], c[3]-c[1]) >= minimum]



def detect(source, crops=None):
    image, gray, background, ink = foreground(source)
    names = [str(n) for n in load_model()['class_names']]
    result = dict(status='no_object', image_size=[image.width, image.height], count=0,
                  counts_per_class={n: 0 for n in names}, score_type='decision_function', objects=[])
    if ink is None or not ink.any(): return result
    labels, components = groups(drop_marks(ink))
    for x1, y1, x2, y2, area, ids in sorted(components, key=lambda c: (c[1], c[0], c[3], c[2])):
        selected = np.isin(labels[y1:y2, x1:x2], ids)
        crop = np.full((y2-y1+2, x2-x1+2), 255, np.uint8)
        normalized = np.clip(gray[y1:y2, x1:x2].astype(np.int16) + 255-background, 0, 255).astype(np.uint8)
        crop[1:-1, 1:-1][selected] = normalized[selected]
        prepared = prepare_image(crop)
        if prepared is None: continue
        prediction = classify_features(hog_features(prepared).reshape(1, -1))
        obj = dict(box=[x1,y1,x2,y2], class_name=prediction['predicted_class'], class_index=prediction['class_index'], top3=prediction['top3'])
        result['objects'].append(obj); result['counts_per_class'][obj['class_name']] += 1
        if crops is not None: crops.append(crop.copy())
    result['count'] = len(result['objects'])
    if result['count']: result['status'] = 'ok'
    return result


def annotate(source, result):
    image, gray, _, _ = foreground(source)
    # Foreground has already composited transparency and chosen the backdrop.
    # Use it for transparent sources so white and black strokes stay visible.
    if 'A' in image.getbands() or 'transparency' in image.info:
        image = Image.fromarray(gray).convert('RGB') if gray is not None else Image.new('RGB', image.size, 'white')
    else:
        image = image.convert('RGB')
    draw = ImageDraw.Draw(image)
    for obj in result['objects']:
        x1,y1,x2,y2 = obj['box']
        draw.rectangle((x1,y1,x2-1,y2-1), outline='red', width=2)
        draw.text((x1,y1), obj['class_name'], fill='red', stroke_width=1, stroke_fill='white')
    return image

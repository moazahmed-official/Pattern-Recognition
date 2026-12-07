import cv2
import numpy as np


def extract_shape_features(image):

    binary = (image < 240).astype(np.uint8)

    contours, _ = cv2.findContours(
        binary.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return np.zeros(12, dtype=np.float32)

    # Get all foreground pixel coordinates
    points = cv2.findNonZero(binary)

    # Bounding Box
    x, y, w, h = cv2.boundingRect(points)

    # Area
    area = cv2.countNonZero(binary)

    # Perimeter
    perimeter = sum(
        cv2.arcLength(c, True)
        for c in contours
    )

    # Aspect Ratio
    aspect_ratio = w / (h + 1e-6)

    # Extent
    extent = area / (w * h + 1e-6)

    # Convex Hull
    hull = cv2.convexHull(points)

    # Create a mask for the convex hull
    hull_mask = np.zeros_like(binary)

    cv2.fillConvexPoly(hull_mask, hull, 1)

    # Count hull pixels
    hull_pixel_area = cv2.countNonZero(hull_mask)

    # Solidity
    solidity = area / (hull_pixel_area + 1e-6)

    # Hu Moments
    moments = cv2.moments(
        binary,
        binaryImage=True
    )

    hu = cv2.HuMoments(moments).flatten()

    # Log transformation
    hu = -np.sign(hu) * np.log10(
        np.abs(hu) + 1e-10
    )

    # Combine all features
    features = [
        area,
        perimeter,
        aspect_ratio,
        extent,
        solidity,
        *hu
    ]

    return np.array(features, dtype=np.float32)

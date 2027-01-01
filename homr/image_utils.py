import os

import cv2
import numpy as np

from homr.type_definitions import NDArray


def read_image(path: str) -> NDArray | None:
    """
    cv2.imread, which on Windows also works for paths with non-ASCII characters.
    None if the file can't be read or isn't an image.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: str, image: NDArray) -> None:
    """
    cv2.imwrite, which on Windows also works for paths with non-ASCII characters
    and raises instead of returning False.
    """
    encoded, data = cv2.imencode(os.path.splitext(path)[1], image)
    if not encoded:
        raise ValueError("Failed to encode " + path)
    data.tofile(path)


def _limit_x(image: NDArray, x: float) -> int:
    return max(0, min(int(image.shape[1] - 1), int(round(x))))


def _limit_y(image: NDArray, y: float) -> int:
    return max(0, min(int(image.shape[0] - 1), int(round(y))))


def crop_image(image: NDArray, x1: float, y1: float, x2: float, y2: float) -> NDArray:
    image, _ignored = crop_image_and_return_new_top(image, x1, y1, x2, y2)
    return image


def crop_image_and_return_new_top(
    image: NDArray, x1: float, y1: float, x2: float, y2: float
) -> tuple[NDArray, NDArray]:
    x_min = min(x1, x2)
    x_max = max(x1, x2)
    y_min = min(y1, y2)
    y_max = max(y1, y2)
    x1_limited = _limit_x(image, x_min)
    y1_limited = _limit_y(image, y_min)
    x2_limited = _limit_x(image, x_max)
    y2_limited = _limit_y(image, y_max)
    new_top_x = np.array([x1_limited, y1_limited])
    return image[y1_limited:y2_limited, x1_limited:x2_limited], new_top_x

"""Conversion of a decoded video frame into something Qt can draw."""

import cv2
import numpy as np
from PyQt6.QtGui import QImage, QPixmap


def bgr_to_qpixmap(frame: np.ndarray) -> QPixmap:
    """Convert an OpenCV BGR frame to a QPixmap at full resolution."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    # QImage wraps the NumPy buffer without copying; .copy() detaches it so
    # the pixmap never depends on the lifetime of the local array.
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)

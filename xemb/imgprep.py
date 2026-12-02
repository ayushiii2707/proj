"""Small-image view for the trained keypoint branch: crop to the table workspace, resize to 112x128.
Used identically for cached training frames and for online evaluation frames."""
import cv2
import numpy as np

CROP = (72, 384, 16, 368)   # rows, cols of the 384x384 frame (drops the floor above the table and the side margins)
OUT_HW = (112, 128)


def prep(img384: np.ndarray) -> np.ndarray:
    r0, r1, c0, c1 = CROP
    return cv2.resize(np.ascontiguousarray(img384[r0:r1, c0:c1]), (OUT_HW[1], OUT_HW[0]), interpolation=cv2.INTER_AREA)

"""Paint observation precision at detector and offline solver boundaries."""
import numpy as np


def float64_paint_frame(marks):
    """Copy native image samples without altering detection metadata or geometry.

    OpenCV preserves its point input dtype during undistortion. Float32 output
    can quantize the tiny camera perturbations used by numerical Jacobians.
    Promote only the final sampled observations, after detection/association.
    Geometry and confidence references remain shared; no source is modified.
    """
    copied = {}
    for label, mark in marks.items():
        item = dict(mark)
        if item.get("2d_pts") is not None:
            item["2d_pts"] = np.array(item["2d_pts"], dtype=np.float64, copy=True)
        copied[label] = item
    return copied


def float64_paint_frames(frames):
    """Protect saved/external observations before mutable solver geometry exists."""
    return None if frames is None else [float64_paint_frame(marks) for marks in frames]

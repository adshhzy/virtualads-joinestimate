"""Two shared base-tilt angles for the offline PTZ comparison.

The mechanical pan axis is B @ [0,0,1], with B=Exp([rx,ry,0]).
The existing camera-to-world rotation is left multiplied by B. The optical
center stays at the shared tripod xyz and the pitch remains in world z=0.
This isolated extension leaves the production four-parameter tripod API intact.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from utils import parse_params as legacy_parse_params
from utils import get_tripod_camera_w2c

MODEL_VERSION = 'shared-pan-axis-exp-xy-v1'


def axis_rotation(tilt_deg):
    angles = np.asarray(tilt_deg, dtype=float)
    if angles.shape != (2,) or not np.isfinite(angles).all():
        raise ValueError('Expected finite [rx,ry] base tilt in degrees.')
    return Rotation.from_rotvec(np.deg2rad(np.r_[angles, 0.])).as_matrix()


def apply_axis_rotation(w2c, rotation):
    pose = np.asarray(w2c, dtype=float)
    base = np.asarray(rotation, dtype=float)
    if np.array_equal(base, np.eye(3)):
        return pose.copy()
    center = -pose[:3,:3].T @ pose[:3,3]
    result = pose.copy()
    result[:3,:3] = pose[:3,:3] @ base.T
    result[:3,3] = -result[:3,:3] @ center
    return result


class AxisTiltParser:
    def __init__(self, tilt_deg=(0.,0.)):
        self.set_tilt(tilt_deg)

    def set_tilt(self, tilt_deg):
        self.tilt_deg = np.asarray(tilt_deg, dtype=float).copy()
        self.rotation = axis_rotation(self.tilt_deg)

    def __call__(self, resolution, camera_params, tripod_params, distort_params=None):
        if len(tripod_params) != 4:
            raise ValueError('This experiment retains the four-parameter fixed-center tripod.')
        K, pose, distortion = legacy_parse_params(resolution, camera_params, tripod_params, distort_params)
        return K, apply_axis_rotation(pose,self.rotation), distortion


def world_camera_angles(w2c):
    """Return [world pan, world tilt, effective world-up roll] in degrees."""
    pose = np.asarray(w2c,dtype=float)
    rotation = pose[:3,:3].T
    look = rotation[:,2]
    tilt = np.arccos(np.clip(look[2],-1.,1.))
    pan = np.arctan2(-look[0],-look[1])
    zero = get_tripod_camera_w2c(tilt,pan,np.zeros(3),0.)[:3,:3].T
    relative = zero.T @ rotation
    roll = np.rad2deg(np.arctan2(relative[0,1],relative[0,0]))
    return np.r_[np.rad2deg(pan),np.rad2deg(tilt),roll]

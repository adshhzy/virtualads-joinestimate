"""Field geometry, camera readouts and native-pixel markers for calibration overlays."""
import cv2
import numpy as np

from ..utils import line_world_coords_3D_interpolated
from ..geometry.pitch_result import physical_wireframe
from ..geometry.distortion_curve import validate_distortion_variable
from ..solver.observations import camera_params_from_K_w2c


def width_anchors(world, width):
    """Resize the six boundary anchors of the nominal pitch, preserving all interior points."""
    if width == 68.:
        return world
    moved = np.array(world, dtype=float, copy=True)
    mask = np.isclose(abs(moved[:, 1]), 34., atol=1.e-8, rtol=0.)
    moved[mask, 1] = np.copysign(width / 2., moved[mask, 1])
    return moved


def width_wireframe(width):
    """Resize the already subdivided physical boundary lines and shift the exterior guides."""
    if width == 68.:
        return line_world_coords_3D_interpolated
    lines = np.array(line_world_coords_3D_interpolated, dtype=float)
    x, y, z = lines[:, :, 0], lines[:, :, 1], lines[:, :, 2]
    vertical = ((x[:, 0] == x[:, 1]) & np.isin(x[:, 0], (-52.5, 0., 52.5))
                & (y[:, 0] != y[:, 1]) & (z == 0.).all(axis=1))
    touch = np.isclose(abs(y), 34., rtol=0., atol=1.e-8).all(axis=1)
    guides = (y < -34.).all(axis=1)
    y[vertical] *= width / 68.
    y[touch] = np.copysign(width / 2., y[touch])
    y[guides] += (68. - width) / 2.
    return lines


def fitted_anchors(world, kpidx, pitch):
    return pitch.anchors(world, kpidx) if pitch.version else width_anchors(world, pitch.width_m)


def fitted_wireframe(pitch):
    if pitch.version:
        return np.concatenate(physical_wireframe(pitch))
    return width_wireframe(pitch.width_m)


def camera_readout(K, camera_params, dist_coeffs, tripod, distort_poly, *,
                   distortion_variable="focal_over_height"):
    """Return frame-specific PTZ/lens values and the shared tripod/lens model."""
    fovy, pan, tilt = np.asarray(camera_params, dtype=float).reshape(-1)[:3]
    validate_distortion_variable(distortion_variable)
    polynomial = np.asarray([] if distort_poly is None else distort_poly, dtype=float)
    if polynomial.ndim > 2:
        raise ValueError("Expected one coefficient vector per shared distortion curve")
    return {
        "pan_deg": float(np.degrees(pan)),
        "tilt_deg": float(np.degrees(tilt)),
        "fovy_deg": float(np.degrees(fovy)),
        "focal_px": float(K[0, 0]),
        "dist_coeffs": [] if dist_coeffs is None else np.asarray(dist_coeffs, dtype=float).ravel().tolist(),
        "tripod": [] if tripod is None else np.asarray(tripod, dtype=float).ravel().tolist(),
        "distort_poly": np.atleast_2d(polynomial).tolist() if polynomial.size else [],
        "distortion_variable": distortion_variable,
    }


def camera_text_lines(info):
    """Format ASCII readouts for OpenCV; each shared polynomial gets its own line."""
    def vector(values):
        return "[" + ", ".join(f"{value:.7g}" for value in values) + "]"

    lines = [
        f"pan {info['pan_deg']:.3f} deg   tilt {info['tilt_deg']:.3f} deg   "
        f"fovy {info['fovy_deg']:.3f} deg   focal {info['focal_px']:.2f} px",
        f"dist_coeffs (this frame): {vector(info['dist_coeffs'])}",
    ]
    tripod = info["tripod"]
    if len(tripod) in (3, 4, 5):
        roll = tripod[3] if len(tripod) >= 4 else 0.0
        line = f"tripod xyz (m): {vector(tripod[:3])}   roll {roll:.5g} deg"
        if len(tripod) == 5:
            line += f"   axis offset {tripod[4]:.5g} m"
        lines.append(line)
    elif tripod:
        lines.append(f"tripod: {vector(tripod)}")
    variable = validate_distortion_variable(info.get("distortion_variable", "focal_over_height"))
    axis = "f/H" if variable == "focal_over_height" else "fovy_rad"
    for k, row in enumerate(info["distort_poly"], start=1):
        lines.append(f"shared k{k}({axis}) coeffs, high power first: {vector(row)}")
    return lines


def draw_frame_readout(image, title, error, info, loc_count=None, tri_label='tripod',
                       poly_label='distort poly'):
    """Draw the original camera readout directly on an image at its native resolution."""
    def write(text, y, scale, color=(255, 0, 0)):
        cv2.putText(image, text, (50, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, 2, cv2.LINE_AA)

    pan, tilt, fovy = info["pan_deg"], info["tilt_deg"], info["fovy_deg"]
    error_text = 'N/A' if error is None else f'{error:.2f} px'
    write(f'{title} | reproj: {error_text}', 80, 1.2, (0, 0, 255))
    write(f'pan/tilt/fovy(deg, params): {pan:.3f} / {tilt:.3f} / {fovy:.3f}', 180, 1.0)
    write(f'focal: {info["focal_px"]:.1f}  fovy: {fovy:.3f} deg', 280, 1.0)
    write(f'dist_coeffs: {np.asarray(info["dist_coeffs"])}', 380, 1.0)
    tp = info["tripod"]
    if len(tp) == 5:
        write(f'{tri_label}(x,y,z,roll,off): [{tp[0]:.3f}, {tp[1]:.3f}, {tp[2]:.3f}, '
              f'{tp[3]:.4f}, {tp[4]:.4f}]', 480, 0.9)
    elif len(tp) == 4:
        write(f'{tri_label}(x,y,z,roll): [{tp[0]:.3f}, {tp[1]:.3f}, {tp[2]:.3f}, '
              f'{tp[3]:.4f}]', 480, 0.9)
    elif tp:
        write(f'{tri_label}: {np.asarray(tp)}', 480, 0.9)
    if info["distort_poly"]:
        coefficients = np.round(np.asarray(info["distort_poly"]).ravel(), 5)
        variable = validate_distortion_variable(info.get("distortion_variable", "focal_over_height"))
        if variable != "focal_over_height":
            poly_label = f"{poly_label}({variable})"
        write(f'{poly_label} coeffs: {coefficients}', 580, 0.9)
    if loc_count is not None:
        write(f'loc matches: {loc_count}', 680, 0.9, (255, 0, 255))
    return image


def _native_pixels(image, points):
    """Round finite, visible coordinates before converting to OpenCV integer pixels."""
    if points is None:
        return []
    height, width = image.shape[:2]
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    inside = (np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1)
              & (points < [width, height]).all(axis=1))
    pixels = np.rint(points[inside]).astype(np.int32)
    return pixels[(pixels < [width, height]).all(axis=1)]


def draw_sift_points(image, points, *, color=(255, 152, 0)):
    """Draw SIFT match endpoints as outlined blue pluses at native image coordinates."""
    centers = [tuple(map(int, pt)) for pt in _native_pixels(image, points)]
    for marker_color, thickness in (((25, 28, 26), 9), ((255, 255, 255), 7), (color, 4)):
        for center in centers:
            cv2.drawMarker(image, center, marker_color, cv2.MARKER_CROSS, 23, thickness, cv2.LINE_AA)
    return image


def draw_global_keypoints(image, observed, projected):
    """Draw observed yellow dots and projected green rings in native pixel coordinates."""
    outline = (25, 28, 26)
    for point in _native_pixels(image, projected):
        center = tuple(map(int, point))
        cv2.circle(image, center, 6, outline, 4, cv2.LINE_AA)
        cv2.circle(image, center, 6, (0, 255, 0), 2, cv2.LINE_AA)
    for point in _native_pixels(image, observed):
        center = tuple(map(int, point))
        cv2.circle(image, center, 4, outline, -1, cv2.LINE_AA)
        cv2.circle(image, center, 3, (0, 255, 255), -1, cv2.LINE_AA)
    return image

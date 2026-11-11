"""Image-normal residuals for measured lower field markings in the distorted camera image."""
import numpy as np
from scipy.optimize import minimize_scalar


LOWER_MARKINGS = frozenset(("Side line bottom", "Big rect. left bottom", "Big rect. right bottom"))
LOWER_MODES = ("ground", "weighted_normal", "unit_normal")


def paint_weights(mark):
    """Standard-deviation and independent-support factors, one per cached paint observation."""
    count = len(mark["2d_pts"])
    if "paint_sigma_px" not in mark or "independent_span_px" not in mark:
        raise ValueError("Weighted lower lines require paint_sigma_px and independent_span_px from visible sampling.")
    sigma = np.asarray(mark["paint_sigma_px"], dtype=float)
    span = np.asarray(mark["independent_span_px"], dtype=float)
    if (sigma.shape != (count,) or span.shape != (count,) or
            not np.isfinite(sigma).all() or not np.isfinite(span).all() or
            np.any(sigma <= 0) or np.any(span < 0)):
        raise ValueError("Invalid per-point paint uncertainty or support span")
    mass = np.clip(span / 60., 0., 1.)
    # At most four independent observations on each frame's one physical line.
    mass *= min(1., 4. / max(mass.sum(), 1.e-12))
    return 0.5 * np.sqrt(mass) / np.hypot(1.5, sigma)


def _curve(t, start, step, focal, center, coeffs):
    """Point, first and second derivatives vs position on an undistorted image segment."""
    k1, k2, p1, p2, k3 = coeffs
    p = start + t[:, None] * step
    r2 = np.einsum("ij,ij->i", p, p)
    dr = 2 * (p @ step)
    ddr = 2 * (step @ step)
    radial = 1 + r2 * (k1 + r2 * (k2 + r2*k3))
    slope = k1 + r2 * (2*k2 + 3*k3*r2)
    d_radial = slope * dr
    dd_radial = (2*k2 + 6*k3*r2) * dr**2 + slope*ddr
    uv = p * radial[:, None]
    tangent = step * radial[:, None] + p * d_radial[:, None]
    curvature = 2*step * d_radial[:, None] + p * dd_radial[:, None]
    if p1 or p2:
        x, y = p.T
        dx, dy = step
        tx = 2*p1*x*y + p2*(r2 + 2*x*x)
        ty = p1*(r2 + 2*y*y) + 2*p2*x*y
        dtxy = dx*y+x*dy
        uv += np.column_stack((tx,ty))
        tangent += np.column_stack((2*p1*dtxy + p2*(dr+4*x*dx),
                                    p1*(dr+4*y*dy) + 2*p2*dtxy))
        curvature += [4*p1*dx*dy+p2*(ddr+4*dx*dx),
                      p1*(ddr+4*dy*dy)+4*p2*dx*dy]
    return uv*focal + center, tangent*focal, curvature*focal


def lower_normal_distance(observed, endpoints, K, w2c, dist_coeffs):
    """Signed normal offset at the closest point of the finite distorted marking, in pixels."""
    observed = np.asarray(observed, dtype=float).reshape(-1, 2)
    if not len(observed):
        return np.empty(0)
    xyz = np.asarray(endpoints, dtype=float) @ w2c[:3,:3].T + w2c[:3,3]
    zmin = 1.e-6
    if xyz[:,2].max() <= zmin:
        # No visible line for this trial camera. Maintain residual length and positive-depth gradient.
        return np.full(len(observed), 4*np.hypot(K[0,2],K[1,2]) + zmin - xyz[:,2].max())
    front = xyz[:,2] > zmin
    if not front.all():
        i = int(np.flatnonzero(~front)[0])
        j = 1-i
        xyz[i] = xyz[j] + (xyz[i]-xyz[j]) * ((zmin-xyz[j,2])/(xyz[i,2]-xyz[j,2]))
    normalized = xyz[:,:2]/xyz[:,2,None]
    start = normalized[0]
    step = normalized[1]-start
    focal = np.diag(K)[:2]
    center = K[:2,2]
    coeffs = np.zeros(5)
    if dist_coeffs is not None:
        coeffs[:len(dist_coeffs)] = dist_coeffs
    def curve(t):
        return _curve(t,start,step,focal,center,coeffs)
    # Include both endpoints and tangential extrema; the grid seed also detects atypical
    # folded projections during optimizer excursions. Normal inlier fits use vectorized Newton.
    grid = np.linspace(0.,1.,17)
    grid_uv = curve(grid)[0]
    sq = ((observed[:,None,:]-grid_uv)**2).sum(axis=2)
    index = np.argmin(sq,axis=1)
    lower = grid[np.maximum(0,index-1)]
    upper = grid[np.minimum(len(grid)-1,index+1)]
    s = grid[index].copy()
    for _ in range(7):
        uv, ds, dds = curve(s)
        delta = uv-observed
        grad = (delta*ds).sum(axis=1)
        hess = (ds*ds+delta*dds).sum(axis=1)
        change = np.divide(grad,hess,out=np.zeros_like(grad),where=hess>0)
        updated = np.clip(s-change,lower,upper)
        difference = np.abs(updated-s).max()
        s = updated
        if difference < 1.e-12:
            break
    uv, tangent, _ = curve(s)
    speed = np.linalg.norm(tangent,axis=1)
    along = ((uv-observed)*tangent).sum(axis=1)/np.maximum(speed,1.e-12)
    broken = ((s>0) & (s<1) & (np.abs(along)>1.e-5)) | ((s==0)&(along<0)) | ((s==1)&(along>0))
    valleys = (sq[:,1:-1]<=sq[:,:-2]) & (sq[:,1:-1]<=sq[:,2:])
    for i in np.flatnonzero(broken | (valleys.sum(axis=1)>1)):
        def distance_at(t):
            q = curve(np.array([t]))[0][0] - observed[i]
            return q @ q
        candidates = [0., 1., s[i]]
        for k in set(np.flatnonzero(valleys[i])+1) | {int(index[i])}:
            a, b = grid[max(k-1,0)], grid[min(k+1,len(grid)-1)]
            candidates.append(minimize_scalar(distance_at, bounds=(a,b), method="bounded",
                                              options={"xatol":1.e-13}).x)
        s[i] = min(candidates, key=distance_at)
    if broken.any() or np.any(valleys.sum(axis=1)>1):
        uv,tangent,_ = curve(s)
        speed = np.linalg.norm(tangent,axis=1)
    if np.any(speed<1.e-10):
        return np.linalg.norm(observed-uv,axis=1)
    normal = np.column_stack((-tangent[:,1],tangent[:,0])) / speed[:,None]
    return ((observed-uv)*normal).sum(axis=1)

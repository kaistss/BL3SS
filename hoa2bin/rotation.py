import torch
import numpy as np
import scipy.special


def cart2sph(x, y, z):
    hxy = np.hypot(x, y)
    r = np.hypot(hxy, z)
    el = np.arctan2(z, hxy)
    az = np.arctan2(y, x)
    return az, el, r

def wrapTo2Pi(az):
    return az % (2 * np.pi)

def fibonacci_sphere(n_points):
    """Near-uniform Fibonacci (golden-spiral) grid of n_points unit vectors, with equal weights.
    Only used as sample points for the least-squares fit of the SH rotation matrix."""
    indices = np.arange(0, n_points, dtype=float) + 0.5
    phi = np.arccos(1 - 2*indices/n_points)
    theta = np.pi * (1 + 5**0.5) * indices
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    w = np.full(n_points, 4*np.pi/n_points)
    return np.stack([x, y, z], axis=1), w

def get_sh_real(order, dirs_az_colat):
    """Real spherical harmonics (ACN order) up to `order` at [n_dirs, 2] (azimuth, colatitude) in rad."""
    n_dirs = dirs_az_colat.shape[0]
    n_coeffs = (order + 1) ** 2
    Y = np.zeros((n_dirs, n_coeffs), dtype=np.float64)
    
    az = dirs_az_colat[:, 0].astype(np.float64)
    colat = dirs_az_colat[:, 1]
    
    idx = 0
    sqrt2 = np.sqrt(2)
    for n in range(order + 1):
        for m in range(-n, n + 1):
            
            # Complex harmonic at the actual azimuth; its real / imaginary parts give the cos / sin
            # (m > 0 / m < 0) real basis functions.
            if hasattr(scipy.special, 'sph_harm_y'):
                y_c = scipy.special.sph_harm_y(n, abs(m), colat, az)
            else:
                y_c = scipy.special.sph_harm(abs(m), n, az, colat)
            
            # SciPy's sph_harm includes the Condon-Shortley phase (-1)^|m|; it is removed so that the
            # basis matches the ACN/SN3D data convention (+x front, +y left).
            y_c_clean = y_c * ((-1)**abs(m))
            
            if m == 0:
                Y[:, idx] = y_c_clean.real
            elif m > 0:
                # m > 0: Real part corresponds to cos(m * az)
                Y[:, idx] = sqrt2 * y_c_clean.real
            else: # m < 0
                # m < 0: Imaginary part corresponds to sin(|m| * az)
                Y[:, idx] = sqrt2 * y_c_clean.imag
                
            idx += 1
            
    return Y

# Fit grid and its SH matrix, per number of points
_fit_grid_cache = {}

def get_sh_rot_mtx(R, order):
    """SH-domain rotation matrix for the 3x3 rotation R, fitted by least squares on a Fibonacci grid
    of 2 (order + 1)^2 points."""
    n_pts = (order + 1)**2 * 2

    if n_pts not in _fit_grid_cache:
        xyz, _ = fibonacci_sphere(n_pts)
        az, el, _ = cart2sph(xyz[:,0], xyz[:,1], xyz[:,2])
        dirs = np.stack([wrapTo2Pi(az), np.pi/2 - el], axis=1)
        Y_orig = get_sh_real(order, dirs)
        _fit_grid_cache[n_pts] = (xyz, Y_orig)
    else:
        xyz, Y_orig = _fit_grid_cache[n_pts]
    
    # Rotate points (vectorized)
    xyz_rot = (R @ xyz.T).T
    az_r, el_r, _ = cart2sph(xyz_rot[:,0], xyz_rot[:,1], xyz_rot[:,2])
    dirs_rot = np.stack([wrapTo2Pi(az_r), np.pi/2 - el_r], axis=1)
    Y_rot = get_sh_real(order, dirs_rot)
    
    # Least squares Y_orig @ M_rot^T = Y_rot via the normal equations (lstsq if singular)
    try:
        M_rot = np.linalg.solve(Y_orig.T @ Y_orig, Y_orig.T @ Y_rot).T
    except np.linalg.LinAlgError:
        # Fallback to lstsq if singular
        M_rot = np.linalg.lstsq(Y_orig, Y_rot, rcond=None)[0].T
    return M_rot

def euler2RotMtx(yaw, pitch, roll):
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    c, s = np.cos(pitch), np.sin(pitch)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    c, s = np.cos(roll), np.sin(roll)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return Rz @ Ry @ Rx

def precompute_rotation_matrices(az_rot_rad, el_rot_rad, order, device):
    """SH rotation matrices of the head-orientation grid (azimuth, elevation in rad), on `device`."""
    print(f"Pre-computing {len(az_rot_rad)} rotation matrices for order {order}...")
    print("This may take a few minutes for high orders...")
    
    num_rotations = len(az_rot_rad)
    n_coeffs = (order + 1) ** 2
    
    rot_matrices = torch.zeros((num_rotations, n_coeffs, n_coeffs), dtype=torch.float32, device=device)
    
    report_every = 10
    for i in range(num_rotations):
        R_head = euler2RotMtx(az_rot_rad[i], -el_rot_rad[i], 0)
        M_head = get_sh_rot_mtx(R_head.T, order)
        rot_matrices[i] = torch.from_numpy(M_head.astype(np.float32))
        
        if (i + 1) % report_every == 0 or (i + 1) == num_rotations:
            print(f"  Progress: {i+1}/{num_rotations} ({(i+1)/num_rotations*100:.1f}%)")
    
    print(f"✓ Pre-computed {num_rotations} rotation matrices on {device}")
    return rot_matrices
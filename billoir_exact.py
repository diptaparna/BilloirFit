"""
Billoir Fast Vertex Fitting with Exact Analytical Jacobians accelerated by Numba.

This module implements the fast vertex fitting method (P. Billoir, 1984; Billoir & Froidevaux, 1989)
using exact closed-form analytical Jacobians for the track perigee model in a uniform magnetic field,
accelerated with Numba JIT compilation and parallel batch fitting capabilities.
"""

import numpy as np
import numba as nb

C = 0.000299792458  # Speed of light conversion factor for [mm], [GeV], [Tesla]
B_Z = 2.0           # Magnetic field along z in Tesla


@nb.njit(fastmath=True)
def wrap_angle(angle):
    """Normalize an angle or angular difference to (-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@nb.njit(fastmath=True)
def track_model(v, p, charge=1.0):
    """
    Predict 5 perigee track parameters [d0, z0, qop, phi_0, theta] from:
      v: vertex position [x, y, z] in mm
      p: 3-momentum [px, py, pz] in GeV
      charge: particle charge in elementary charge units (+1.0 or -1.0)
    """
    x = v[0]
    y = v[1]
    z = v[2]
    px = p[0]
    py = p[1]
    pz = p[2]

    pt = max(np.hypot(px, py), 1e-12)
    p_mag = np.hypot(pt, pz)
    phi = np.arctan2(py, px)

    cos_theta = pz / p_mag
    if cos_theta > 1.0:
        cos_theta = 1.0
    elif cos_theta < -1.0:
        cos_theta = -1.0
    theta = np.arccos(cos_theta)
    qop = charge / p_mag

    a = -C * B_Z * charge
    rho = a / pt
    R = 1.0 / rho

    xc = x - py / a
    yc = y + px / a
    rc = max(np.hypot(xc, yc), 1e-12)

    sign_R = 1.0 if R > 0.0 else (-1.0 if R < 0.0 else 0.0)
    abs_R = abs(R)
    d0 = sign_R * (rc - abs_R)

    phi_c = np.arctan2(yc, xc)
    phi_0 = wrap_angle(phi_c - sign_R * (np.pi / 2.0))
    delta_phi = wrap_angle(phi_0 - phi)
    z0 = z + R * delta_phi * (pz / pt)

    res = np.empty(5, dtype=np.float64)
    res[0] = d0
    res[1] = z0
    res[2] = qop
    res[3] = phi_0
    res[4] = theta
    return res


@nb.njit(fastmath=True)
def track_params_to_momentum(q):
    """
    Estimate 3-momentum [px, py, pz] from 5 perigee parameters:
    q = [d0, z0, qop, phi, theta].
    """
    d0 = q[0]
    z0 = q[1]
    qop = q[2]
    phi = q[3]
    theta = q[4]

    abs_qop = abs(qop)
    p_mag = 1.0 / abs_qop if abs_qop > 1e-12 else 1e12
    pt = max(p_mag * np.sin(theta), 1e-12)

    res = np.empty(3, dtype=np.float64)
    res[0] = pt * np.cos(phi)
    res[1] = pt * np.sin(phi)
    res[2] = p_mag * np.cos(theta)
    return res


@nb.njit(fastmath=True)
def compute_jacobians(v, p, charge=1.0):
    """
    Compute base track parameters and exact analytical Jacobians:
      D = dq/dv (5 x 3)
      E = dq/dp (5 x 3)
    where:
      q = [d0, z0, qop, phi_0, theta]
      v = [x, y, z]
      p = [px, py, pz]
    """
    x = v[0]
    y = v[1]
    z = v[2]
    px = p[0]
    py = p[1]
    pz = p[2]

    pt2 = px * px + py * py
    pt = max(np.sqrt(pt2), 1e-12)
    p_mag2 = pt2 + pz * pz
    p_mag = max(np.sqrt(p_mag2), 1e-12)

    a = -C * B_Z * charge
    abs_a = abs(a)
    sign_a = 1.0 if a > 0.0 else (-1.0 if a < 0.0 else 0.0)
    R = pt / a

    xc = x - py / a
    yc = y + px / a
    rc2 = xc * xc + yc * yc
    rc = max(np.sqrt(rc2), 1e-12)

    phi = np.arctan2(py, px)
    phi_c = np.arctan2(yc, xc)
    phi_0 = wrap_angle(phi_c - sign_a * (np.pi / 2.0))
    delta_phi = wrap_angle(phi_0 - phi)

    cos_theta = pz / p_mag
    if cos_theta > 1.0:
        cos_theta = 1.0
    elif cos_theta < -1.0:
        cos_theta = -1.0
    theta = np.arccos(cos_theta)
    qop = charge / p_mag

    d0 = sign_a * rc - R
    z0 = z + (pz / a) * delta_phi

    q_base = np.empty(5, dtype=np.float64)
    q_base[0] = d0
    q_base[1] = z0
    q_base[2] = qop
    q_base[3] = phi_0
    q_base[4] = theta

    # Jacobian D = dq / dv (5 x 3)
    # Rows: 0: d0, 1: z0, 2: qop, 3: phi_0, 4: theta
    # Cols: 0: x,  1: y,  2: z
    D = np.zeros((5, 3), dtype=np.float64)
    D[0, 0] = sign_a * (xc / rc)
    D[0, 1] = sign_a * (yc / rc)
    D[3, 0] = -yc / rc2
    D[3, 1] = xc / rc2
    D[1, 0] = (pz / a) * D[3, 0]
    D[1, 1] = (pz / a) * D[3, 1]
    D[1, 2] = 1.0

    # Jacobian E = dq / dp (5 x 3)
    # Rows: 0: d0, 1: z0, 2: qop, 3: phi_0, 4: theta
    # Cols: 0: px, 1: py, 2: pz
    E = np.zeros((5, 3), dtype=np.float64)
    E[0, 0] = (yc / rc) / abs_a - px / (a * pt)
    E[0, 1] = -(xc / rc) / abs_a - py / (a * pt)
    E[3, 0] = xc / (a * rc2)
    E[3, 1] = yc / (a * rc2)

    d_dphi_dpx = E[3, 0] + py / pt2
    d_dphi_dpy = E[3, 1] - px / pt2
    E[1, 0] = (pz / a) * d_dphi_dpx
    E[1, 1] = (pz / a) * d_dphi_dpy
    E[1, 2] = delta_phi / a

    E[2, 0] = -qop * px / p_mag2
    E[2, 1] = -qop * py / p_mag2
    E[2, 2] = -qop * pz / p_mag2

    E[4, 0] = px * pz / (pt * p_mag2)
    E[4, 1] = py * pz / (pt * p_mag2)
    E[4, 2] = -pt / p_mag2

    return q_base, D, E


compute_jacobians_analytic = compute_jacobians


@nb.njit(fastmath=True)
def _inv3x3(A):
    """Fast closed-form 3x3 matrix inverse."""
    det = (
        A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
        - A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0])
        + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0])
    )
    if abs(det) < 1e-30:
        inv_det = 0.0
    else:
        inv_det = 1.0 / det

    invA = np.empty((3, 3), dtype=np.float64)
    invA[0, 0] = (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]) * inv_det
    invA[0, 1] = (A[0, 2] * A[2, 1] - A[0, 1] * A[2, 2]) * inv_det
    invA[0, 2] = (A[0, 1] * A[1, 2] - A[0, 2] * A[1, 1]) * inv_det

    invA[1, 0] = (A[1, 2] * A[2, 0] - A[1, 0] * A[2, 2]) * inv_det
    invA[1, 1] = (A[0, 0] * A[2, 2] - A[0, 2] * A[2, 0]) * inv_det
    invA[1, 2] = (A[0, 2] * A[1, 0] - A[0, 0] * A[1, 2]) * inv_det

    invA[2, 0] = (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]) * inv_det
    invA[2, 1] = (A[0, 1] * A[2, 0] - A[0, 0] * A[2, 1]) * inv_det
    invA[2, 2] = (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]) * inv_det
    return invA


@nb.njit(fastmath=True)
def _inv5x5(A):
    """Fast 5x5 Gauss-Jordan matrix inverse with partial pivoting."""
    aug = np.empty((5, 10), dtype=np.float64)
    for i in range(5):
        for j in range(5):
            aug[i, j] = A[i, j]
            aug[i, j + 5] = 1.0 if i == j else 0.0

    for i in range(5):
        max_row = i
        max_val = abs(aug[i, i])
        for k in range(i + 1, 5):
            val = abs(aug[k, i])
            if val > max_val:
                max_val = val
                max_row = k
        if max_row != i:
            for j in range(10):
                tmp = aug[i, j]
                aug[i, j] = aug[max_row, j]
                aug[max_row, j] = tmp

        pivot = aug[i, i]
        if abs(pivot) < 1e-30:
            return np.zeros((5, 5), dtype=np.float64)
        inv_pivot = 1.0 / pivot
        for j in range(i, 10):
            aug[i, j] *= inv_pivot

        for k in range(5):
            if k != i:
                factor = aug[k, i]
                if factor != 0.0:
                    for j in range(i, 10):
                        aug[k, j] -= factor * aug[i, j]

    invA = np.empty((5, 5), dtype=np.float64)
    for i in range(5):
        for j in range(5):
            invA[i, j] = aug[i, j + 5]
    return invA


@nb.njit(fastmath=True)
def _billoir_vertex_fit_core(track_params, V_inv_all, v_init, max_iter=30, tol=1e-5):
    """Fast JIT core for Billoir vertex fit using exact analytical Jacobians."""
    n_tracks = track_params.shape[0]
    v = v_init.copy()
    charges = np.empty(n_tracks, dtype=np.float64)
    track_p = np.empty((n_tracks, 3), dtype=np.float64)
    for i in range(n_tracks):
        q = track_params[i]
        charges[i] = 1.0 if q[2] >= 0.0 else -1.0
        p = track_params_to_momentum(q)
        track_p[i, 0] = p[0]
        track_p[i, 1] = p[1]
        track_p[i, 2] = p[2]

    all_D = np.empty((n_tracks, 5, 3), dtype=np.float64)
    all_E_T_V_inv = np.empty((n_tracks, 3, 5), dtype=np.float64)
    all_W_p = np.empty((n_tracks, 3, 3), dtype=np.float64)
    all_delta_q = np.empty((n_tracks, 5), dtype=np.float64)

    v_cov = np.zeros((3, 3), dtype=np.float64)
    for _ in range(max_iter):
        A = np.zeros((3, 3), dtype=np.float64)
        B = np.zeros(3, dtype=np.float64)

        for i in range(n_tracks):
            q_meas = track_params[i]
            V_inv = V_inv_all[i]
            p = track_p[i]
            chg = charges[i]

            q_pred, D, E = compute_jacobians(v, p, charge=chg)

            delta_q = np.empty(5, dtype=np.float64)
            for k in range(5):
                delta_q[k] = q_meas[k] - q_pred[k]
            delta_q[3] = wrap_angle(delta_q[3])

            E_T_V_inv = E.T @ V_inv
            W_p = _inv3x3(E_T_V_inv @ E)
            D_T_V_inv = D.T @ V_inv
            M_ED = E_T_V_inv @ D
            v_E_delta = E_T_V_inv @ delta_q
            W_p_v_E = W_p @ v_E_delta

            A += D_T_V_inv @ D - M_ED.T @ W_p @ M_ED
            B += D_T_V_inv @ delta_q - M_ED.T @ W_p_v_E

            all_D[i] = D
            all_E_T_V_inv[i] = E_T_V_inv
            all_W_p[i] = W_p
            all_delta_q[i] = delta_q

        v_cov = _inv3x3(A)
        delta_v = v_cov @ B
        v += delta_v

        for i in range(n_tracks):
            res = all_delta_q[i] - all_D[i] @ delta_v
            res[3] = wrap_angle(res[3])
            track_p[i] += all_W_p[i] @ (all_E_T_V_inv[i] @ res)

        step_norm2 = delta_v[0] * delta_v[0] + delta_v[1] * delta_v[1] + delta_v[2] * delta_v[2]
        if step_norm2 < tol * tol:
            break

    chi2 = 0.0
    for i in range(n_tracks):
        q_final = track_model(v, track_p[i], charge=charges[i])
        residual = np.empty(5, dtype=np.float64)
        for k in range(5):
            residual[k] = track_params[i, k] - q_final[k]
        residual[3] = wrap_angle(residual[3])
        chi2 += residual.T @ V_inv_all[i] @ residual

    return v, v_cov, track_p, chi2, 2 * n_tracks - 3


@nb.njit(parallel=True, fastmath=True)
def _billoir_vertex_fit_batch_3d(track_params_batch, cov_diag_batch, v_init_batch, max_iter=30, tol=1e-5):
    """Parallel batch fitting with diagonal covariance matrices."""
    N_verts = track_params_batch.shape[0]
    N_tracks = track_params_batch.shape[1]

    fitted_v = np.empty((N_verts, 3), dtype=np.float64)
    fitted_v_cov = np.empty((N_verts, 3, 3), dtype=np.float64)
    fitted_track_p = np.empty((N_verts, N_tracks, 3), dtype=np.float64)
    fitted_chi2 = np.empty(N_verts, dtype=np.float64)
    fitted_ndf = np.empty(N_verts, dtype=np.int64)

    for v_idx in nb.prange(N_verts):
        V_inv = np.zeros((N_tracks, 5, 5), dtype=np.float64)
        for t_idx in range(N_tracks):
            for k in range(5):
                V_inv[t_idx, k, k] = 1.0 / cov_diag_batch[v_idx, t_idx, k]

        v, v_cov, track_p, chi2, ndf = _billoir_vertex_fit_core(
            track_params_batch[v_idx], V_inv, v_init_batch[v_idx], max_iter, tol
        )
        fitted_v[v_idx] = v
        fitted_v_cov[v_idx] = v_cov
        fitted_track_p[v_idx] = track_p
        fitted_chi2[v_idx] = chi2
        fitted_ndf[v_idx] = ndf

    return fitted_v, fitted_v_cov, fitted_track_p, fitted_chi2, fitted_ndf


@nb.njit(parallel=True, fastmath=True)
def _billoir_vertex_fit_batch_4d(track_params_batch, cov_matrices_batch, v_init_batch, max_iter=30, tol=1e-5):
    """Parallel batch fitting with full 5x5 covariance matrices."""
    N_verts = track_params_batch.shape[0]
    N_tracks = track_params_batch.shape[1]

    fitted_v = np.empty((N_verts, 3), dtype=np.float64)
    fitted_v_cov = np.empty((N_verts, 3, 3), dtype=np.float64)
    fitted_track_p = np.empty((N_verts, N_tracks, 3), dtype=np.float64)
    fitted_chi2 = np.empty(N_verts, dtype=np.float64)
    fitted_ndf = np.empty(N_verts, dtype=np.int64)

    for v_idx in nb.prange(N_verts):
        V_inv = np.empty((N_tracks, 5, 5), dtype=np.float64)
        for t_idx in range(N_tracks):
            V_inv[t_idx] = _inv5x5(cov_matrices_batch[v_idx, t_idx])

        v, v_cov, track_p, chi2, ndf = _billoir_vertex_fit_core(
            track_params_batch[v_idx], V_inv, v_init_batch[v_idx], max_iter, tol
        )
        fitted_v[v_idx] = v
        fitted_v_cov[v_idx] = v_cov
        fitted_track_p[v_idx] = track_p
        fitted_chi2[v_idx] = chi2
        fitted_ndf[v_idx] = ndf

    return fitted_v, fitted_v_cov, fitted_track_p, fitted_chi2, fitted_ndf


def _prepare_v_inv(cov):
    """Convert input covariance matrices to weight matrices (inverse covariance)."""
    cov = np.ascontiguousarray(cov, dtype=np.float64)
    if cov.ndim == 2:  # (N_tracks, 5) diagonal variances
        n_tracks = cov.shape[0]
        V_inv = np.zeros((n_tracks, 5, 5), dtype=np.float64)
        for i in range(n_tracks):
            for k in range(5):
                V_inv[i, k, k] = 1.0 / cov[i, k]
        return V_inv
    elif cov.ndim == 3:  # (N_tracks, 5, 5) full covariance matrices
        n_tracks = cov.shape[0]
        V_inv = np.empty((n_tracks, 5, 5), dtype=np.float64)
        for i in range(n_tracks):
            V_inv[i] = _inv5x5(cov[i])
        return V_inv
    else:
        raise ValueError(
            f"Expected covariance matrix of shape (N, 5) or (N, 5, 5), got shape {cov.shape}"
        )


def billoir_vertex_fit(
    track_params, cov_matrices, v_init, max_iter=30, tol=1e-5
):
    """
    Fast vertex fitting using the Billoir method with exact analytical Jacobians,
    accelerated by Numba.

    Parameters:
    -----------
    track_params : list or array-like of shape (N, 5)
        Perigee track parameters [d0, z0, qop, phi, theta] for each track.
    cov_matrices : list or array-like of shape (N, 5, 5) or (N, 5)
        Covariance matrices (or diagonal variance vectors) for each track.
    v_init : array-like of shape (3,)
        Initial vertex estimate [x, y, z].
    max_iter : int, optional
        Maximum number of fit iterations (default: 30).
    tol : float, optional
        Convergence tolerance on vertex step norm (default: 1e-5).

    Returns:
    --------
    v : ndarray of shape (3,)
        Fitted vertex position.
    v_cov : ndarray of shape (3, 3)
        Covariance matrix of the fitted vertex.
    track_p : list of ndarrays of shape (3,)
        Fitted 3-momenta for each track at the vertex.
    chi2 : float
        Total chi-squared of the fit.
    ndf : int
        Number of degrees of freedom (2 * N_tracks - 3).
    """
    tp = np.ascontiguousarray(track_params, dtype=np.float64)
    v_in = np.ascontiguousarray(v_init, dtype=np.float64)
    n_tracks = tp.shape[0]

    if n_tracks < 2:
        raise ValueError(
            f"At least 2 tracks are required for an unconstrained 3D vertex fit (got {n_tracks})."
        )

    V_inv = _prepare_v_inv(cov_matrices)

    v, v_cov, track_p, chi2, ndf = _billoir_vertex_fit_core(
        tp, V_inv, v_in, int(max_iter), float(tol)
    )

    return v, v_cov, [track_p[i] for i in range(n_tracks)], float(chi2), int(ndf)


def billoir_vertex_fit_batch(
    track_params_batch,
    cov_matrices_batch,
    v_init_batch=None,
    max_iter=30,
    tol=1e-5,
):
    """
    Parallel high-throughput batch vertex fitting across multiple candidate vertices.

    Parameters:
    -----------
    track_params_batch : array-like of shape (M, N, 5)
        Perigee parameters for M vertices, each with N tracks.
    cov_matrices_batch : array-like of shape (M, N, 5, 5) or (M, N, 5)
        Covariance matrices (or diagonal variances) for M vertices.
    v_init_batch : array-like of shape (M, 3), optional
        Initial vertex seeds. Defaults to zeros if not provided.
    max_iter : int, optional
        Maximum number of fit iterations (default: 30).
    tol : float, optional
        Convergence tolerance on vertex step norm (default: 1e-5).

    Returns:
    --------
    v_batch : ndarray of shape (M, 3)
        Fitted vertex positions.
    v_cov_batch : ndarray of shape (M, 3, 3)
        Vertex covariance matrices.
    track_p_batch : ndarray of shape (M, N, 3)
        Fitted track 3-momenta.
    chi2_batch : ndarray of shape (M,)
        Total chi-squared for each vertex.
    ndf_batch : ndarray of shape (M,)
        Degrees of freedom for each vertex.
    """
    tp_batch = np.ascontiguousarray(track_params_batch, dtype=np.float64)
    N_verts, N_tracks, _ = tp_batch.shape

    if N_tracks < 2:
        raise ValueError(
            f"At least 2 tracks are required for an unconstrained 3D vertex fit (got {N_tracks})."
        )

    if v_init_batch is None:
        v_in_batch = np.zeros((N_verts, 3), dtype=np.float64)
    else:
        v_in_batch = np.ascontiguousarray(v_init_batch, dtype=np.float64)

    cov_batch = np.ascontiguousarray(cov_matrices_batch, dtype=np.float64)

    if cov_batch.ndim == 3:  # (N_verts, N_tracks, 5)
        return _billoir_vertex_fit_batch_3d(
            tp_batch, cov_batch, v_in_batch, int(max_iter), float(tol)
        )
    elif cov_batch.ndim == 4:  # (N_verts, N_tracks, 5, 5)
        return _billoir_vertex_fit_batch_4d(
            tp_batch, cov_batch, v_in_batch, int(max_iter), float(tol)
        )
    else:
        raise ValueError(
            f"Expected batch covariance of shape (M, N, 5) or (M, N, 5, 5), got {cov_batch.shape}"
        )


def _warmup_jit():
    """Warm up JIT compilation on module import for zero first-call latency."""
    dummy_tp = np.array(
        [[0.1, 10.1, 1.0, 0.5, 1.0], [-0.1, 9.9, -1.0, 0.4, 1.1]], dtype=np.float64
    )
    dummy_cov = np.array([np.eye(5), np.eye(5)], dtype=np.float64)
    dummy_v = np.zeros(3, dtype=np.float64)

    billoir_vertex_fit(dummy_tp, dummy_cov, dummy_v, max_iter=2)


# Trigger JIT warmup on import
_warmup_jit()


if __name__ == "__main__":
    import time

    print("=== Billoir Vertex Fit with Exact Analytical Jacobians (Numba) ===")
    true_v = np.array([0.5, -0.2, 10.0])
    true_momenta = [
        np.array([1.5, 0.0, 1.0]),    # Track 1 (q = +1)
        np.array([-0.75, 1.3, 1.0]),  # Track 2 (q = -1)
        np.array([-0.75, -1.3, 1.0]), # Track 3 (q = +1)
    ]
    true_charges = [1.0, -1.0, 1.0]

    np.random.seed(42)
    simulated_params = []
    simulated_covs = []

    for p_true, chg in zip(true_momenta, true_charges):
        q_true = track_model(true_v, p_true, charge=chg)
        sigmas = np.array([0.002, 0.004, 0.001, 0.002, 0.002])
        cov = np.diag(sigmas**2)
        q_measured = q_true + np.random.normal(0, sigmas)
        simulated_params.append(q_measured)
        simulated_covs.append(cov)

    crude_vertex_seed = [0.0, 0.0, 8.0]
    fitted_v, covariance, fitted_p, chi2, ndf = billoir_vertex_fit(
        simulated_params, simulated_covs, crude_vertex_seed, max_iter=30
    )

    print(f"True Vertex:      {true_v}")
    print(f"Fitted Vertex:    {np.round(fitted_v, 4)}")
    print(f"Uncertainties:   ±{np.round(np.sqrt(np.diag(covariance)), 4)}")
    print(f"Total Chi^2:      {chi2:.4f}")
    print(f"NDF:              {ndf}")
    print(f"Reduced Chi^2:    {chi2 / ndf:.4f}")

    # Micro-benchmark single fits
    N_bench = 20000
    t0 = time.perf_counter()
    for _ in range(N_bench):
        billoir_vertex_fit(
            simulated_params, simulated_covs, crude_vertex_seed, max_iter=30
        )
    t1 = time.perf_counter()
    single_us = ((t1 - t0) / N_bench) * 1e6
    print(f"\nBenchmark (Single Vertex Fit): {single_us:.2f} µs / fit ({N_bench / (t1 - t0):.0f} fits/sec)")

    # Benchmark parallel batch fits
    M_batch = 50000
    tp_batch = np.array([simulated_params for _ in range(M_batch)])
    cov_batch = np.array([simulated_covs for _ in range(M_batch)])
    v_init_batch = np.array([crude_vertex_seed for _ in range(M_batch)])

    # Warmup batch
    billoir_vertex_fit_batch(tp_batch[:10], cov_batch[:10], v_init_batch[:10])

    t0 = time.perf_counter()
    v_b, cov_b, p_b, chi2_b, ndf_b = billoir_vertex_fit_batch(
        tp_batch, cov_batch, v_init_batch
    )
    t1 = time.perf_counter()
    batch_us = ((t1 - t0) / M_batch) * 1e6
    print(f"Benchmark (Batch Parallel Fit): {batch_us:.2f} µs / vertex ({M_batch / (t1 - t0):.0f} vertices/sec)")


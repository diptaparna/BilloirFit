import numpy as np

# Constants
C = 0.000299792458  # Speed of light constant for [mm], [GeV], [Tesla]
B_Z = 2.0  # Magnetic field in Tesla


def wrap_angle(angle):
    """
    Normalize an angle or angular difference to the range (-pi, pi].
    """
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def track_model(v, p, charge=1.0):
    """
    Predict 5 perigee track parameters [d0, z0, qop, phi_0, theta] from vertex position,
    momentum, and particle charge in a uniform B_z magnetic field.

    Parameters:
    -----------
    v : array-like of shape (3,)
        Vertex position [x, y, z] in mm.
    p : array-like of shape (3,)
        3-momentum [px, py, pz] in GeV.
    charge : float, optional
        Particle electric charge in units of elementary charge e (+1.0 or -1.0, default: 1.0).

    Returns:
    --------
    q : ndarray of shape (5,)
        Perigee parameters [d0, z0, qop, phi_0, theta] where:
        d0 : signed transverse impact parameter in mm
        z0 : longitudinal impact parameter in mm
        qop : charge / |p| in 1/GeV
        phi_0 : azimuthal momentum angle at perigee in radians (-pi, pi]
        theta : polar angle in radians [0, pi]
    """
    x, y, z = v
    px, py, pz = p

    pt = np.hypot(px, py)
    if pt < 1e-12:
        pt = 1e-12

    p_mag = np.hypot(pt, pz)
    phi = np.arctan2(py, px)
    theta = np.arccos(np.clip(pz / p_mag, -1.0, 1.0))
    qop = charge / p_mag

    a = -C * B_Z * charge
    rho = a / pt
    R = 1.0 / rho

    xc = x - (py / a)
    yc = y + (px / a)
    rc = np.hypot(xc, yc)

    # Signed transverse impact parameter in standard ACTS / ATLAS perigee convention
    d0 = np.sign(R) * (rc - abs(R))

    # Direction to circle center from origin
    phi_c = np.arctan2(yc, xc)

    # Momentum direction at perigee
    phi_0 = phi_c - np.sign(R) * (np.pi / 2.0)
    phi_0 = wrap_angle(phi_0)

    # Angular displacement along helix from vertex to perigee
    delta_phi = wrap_angle(phi_0 - phi)
    s_peri = R * delta_phi

    # Longitudinal impact parameter
    z0 = z + s_peri * (pz / pt)

    return np.array([d0, z0, qop, phi_0, theta], dtype=float)


def track_params_to_momentum(q):
    """
    Estimate 3-momentum (px, py, pz) from the 5 perigee track parameters:
    q = [d0, z0, qop, phi, theta].
    """
    d0, z0, qop, phi, theta = q
    p_mag = 1.0 / abs(qop) if abs(qop) > 1e-12 else 1e12
    pt = p_mag * np.sin(theta)
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = p_mag * np.cos(theta)
    return np.array([px, py, pz], dtype=float)


def compute_jacobians_numeric(v, p, charge=1.0, eps=1e-6):
    """
    Compute Jacobians D = dq/dv (5x3) and E = dq/dp (5x3) using central differences
    with proper angular branch-cut normalization.
    """
    q_base = track_model(v, p, charge=charge)

    D = np.zeros((5, 3))
    for i in range(3):
        v_step = v.copy()
        v_step[i] += eps
        q_plus = track_model(v_step, p, charge=charge)
        v_step[i] -= 2 * eps
        q_minus = track_model(v_step, p, charge=charge)

        diff = q_plus - q_minus
        diff[3] = wrap_angle(diff[3])
        D[:, i] = diff / (2 * eps)

    E = np.zeros((5, 3))
    for i in range(3):
        p_step = p.copy()
        p_step[i] += eps
        q_plus = track_model(v, p_step, charge=charge)
        p_step[i] -= 2 * eps
        q_minus = track_model(v, p_step, charge=charge)

        diff = q_plus - q_minus
        diff[3] = wrap_angle(diff[3])
        E[:, i] = diff / (2 * eps)

    return q_base, D, E


def billoir_vertex_fit(track_params, cov_matrices, v_init, max_iter=20, tol=1e-5):
    """
    Fast vertex fitting using the Billoir method.

    Parameters:
    -----------
    track_params : list or array-like of shape (N, 5)
        List or array of 5 perigee track parameters [d0, z0, qop, phi, theta] for each track.
    cov_matrices : list or array-like of shape (N, 5, 5) or (N, 5)
        List or array of 5x5 covariance matrices (or length-5 diagonal variance vectors) for each track.
    v_init : array-like of shape (3,)
        Initial vertex estimate [x, y, z].
    max_iter : int, optional
        Maximum number of fit iterations (default: 20).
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
    if len(track_params) != len(cov_matrices):
        raise ValueError(
            f"Length mismatch: {len(track_params)} track parameters but {len(cov_matrices)} covariance matrices."
        )
    if len(track_params) < 2:
        raise ValueError(
            f"At least 2 tracks are required for an unconstrained 3D vertex fit (got {len(track_params)})."
        )

    v = np.array(v_init, dtype=float)

    parsed_q = []
    parsed_V_inv = []
    charges = []
    track_p = []

    for q_raw, cov_raw in zip(track_params, cov_matrices):
        q = np.asarray(q_raw, dtype=float)
        cov = np.asarray(cov_raw, dtype=float)

        if cov.ndim == 1:
            V_inv = np.diag(1.0 / cov)
        elif cov.ndim == 2 and cov.shape == (5, 5):
            V_inv = np.linalg.inv(cov)
        else:
            raise ValueError(
                f"Expected covariance matrix of shape (5, 5) or (5,), got {cov.shape}"
            )

        qop = q[2]
        chg = 1.0 if qop >= 0 else -1.0

        parsed_q.append(q)
        parsed_V_inv.append(V_inv)
        charges.append(chg)
        track_p.append(track_params_to_momentum(q))

    n_tracks = len(parsed_q)

    for iteration in range(max_iter):
        A = np.zeros((3, 3))
        B = np.zeros(3)
        track_steps = []

        for i in range(n_tracks):
            q_meas = parsed_q[i]
            V_inv = parsed_V_inv[i]
            p = track_p[i]
            chg = charges[i]

            q_pred, D, E = compute_jacobians_numeric(v, p, charge=chg)
            delta_q = q_meas - q_pred
            delta_q[3] = wrap_angle(delta_q[3])

            E_T_V_inv = E.T @ V_inv
            W_p = np.linalg.inv(E_T_V_inv @ E)
            G = V_inv - (V_inv @ E @ W_p @ E_T_V_inv)

            A += D.T @ G @ D
            B += D.T @ G @ delta_q

            track_steps.append(
                {"D": D, "E_T_V_inv": E_T_V_inv, "W_p": W_p, "delta_q": delta_q}
            )

        v_cov = np.linalg.inv(A)
        delta_v = v_cov @ B
        v += delta_v

        for i, step in enumerate(track_steps):
            res = step["delta_q"] - (step["D"] @ delta_v)
            res[3] = wrap_angle(res[3])
            delta_p = step["W_p"] @ (step["E_T_V_inv"] @ res)
            track_p[i] += delta_p

        if np.linalg.norm(delta_v) < tol:
            break

    # Calculate final Chi-Squared value using the post-fit parameters
    chi2 = 0.0
    for i in range(n_tracks):
        q_meas = parsed_q[i]
        V_inv = parsed_V_inv[i]
        q_final = track_model(v, track_p[i], charge=charges[i])
        residual = q_meas - q_final
        residual[3] = wrap_angle(residual[3])
        chi2 += float(residual.T @ V_inv @ residual)

    # Degrees of freedom: 5 * N - (3 + 3 * N) = 2 * N - 3
    ndf = 2 * n_tracks - 3

    return v, v_cov, track_p, chi2, ndf


# ==========================================
# RUNNING THE TEST
# ==========================================
if __name__ == "__main__":
    true_v = np.array([0.5, -0.2, 10.0])
    # A mixed-charge tripod configuration with positive and negative tracks
    true_momenta = [
        np.array([1.5, 0.0, 1.0]),   # Pointing forward-right (q = +1)
        np.array([-0.75, 1.3, 1.0]),  # Pointing forward-left (q = -1)
        np.array([-0.75, -1.3, 1.0]), # Pointing backward-left (q = +1)
    ]
    true_charges = [1.0, -1.0, 1.0]

    simulated_params = []
    simulated_covs = []
    np.random.seed(42)

    for p_true, chg in zip(true_momenta, true_charges):
        q_true = track_model(true_v, p_true, charge=chg)

        sigmas = np.array([0.002, 0.004, 0.001, 0.002, 0.002])
        cov = np.diag(sigmas**2)

        q_measured = q_true + np.random.normal(0, sigmas)

        simulated_params.append(q_measured)
        simulated_covs.append(cov)

    crude_vertex_seed = [0.0, 0.0, 8.0]
    fitted_v, covariance, fitted_p, chi2, ndf = billoir_vertex_fit(
        simulated_params, simulated_covs, crude_vertex_seed, max_iter=20
    )

    print("--- BILLOIR FIT RESULTS ---")
    print(f"True Vertex:      {true_v}")
    print(f"Fitted Vertex:    {np.round(fitted_v, 4)}")
    print(f"Uncertainties:   ±{np.round(np.sqrt(np.diag(covariance)), 4)}")
    print("-" * 27)
    print(f"Total Chi^2:      {chi2:.4f}")
    print(f"NDF:              {ndf}")
    print(f"Reduced Chi^2:    {chi2 / ndf:.4f}")

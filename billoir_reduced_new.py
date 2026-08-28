import numpy as np

C = 0.000299792458
B_Z = 2.0


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def track_model(v, p, charge=1.0):
    x, y, z = v
    px, py, pz = p
    pt = max(float(np.hypot(px, py)), 1e-12)
    p_mag = np.hypot(pt, pz)
    phi = np.arctan2(py, px)
    theta = np.arccos(np.clip(pz / p_mag, -1.0, 1.0))
    qop = charge / p_mag

    a = -C * B_Z * charge
    rho = a / pt
    R = 1.0 / rho

    xc, yc = x - py / a, y + px / a
    rc = max(float(np.hypot(xc, yc)), 1e-12)
    d0 = np.sign(R) * (rc - abs(R))
    phi_c = np.arctan2(yc, xc)
    phi_0 = wrap_angle(phi_c - np.sign(R) * (np.pi / 2.0))
    delta_phi = wrap_angle(phi_0 - phi)
    z0 = z + R * delta_phi * (pz / pt)

    return np.array([d0, z0, qop, phi_0, theta], dtype=float)


def track_params_to_momentum(q):
    d0, z0, qop, phi, theta = q
    p_mag = 1.0 / abs(qop) if abs(qop) > 1e-12 else 1e12
    pt = max(p_mag * np.sin(theta), 1e-12)
    return np.array(
        [pt * np.cos(phi), pt * np.sin(phi), p_mag * np.cos(theta)], dtype=float
    )


def compute_jacobians_numeric(v, p, charge=1.0, eps=1e-6):
    q_base = track_model(v, p, charge=charge)
    D, E = np.zeros((5, 3)), np.zeros((5, 3))
    for i in range(3):
        v_step = v.copy()
        v_step[i] += eps
        q_plus = track_model(v_step, p, charge=charge)
        v_step[i] -= 2 * eps
        q_minus = track_model(v_step, p, charge=charge)
        diff = q_plus - q_minus
        diff[3] = wrap_angle(diff[3])
        D[:, i] = diff / (2 * eps)

        p_step = p.copy()
        # Scale step relative to |p_i| to avoid floating-point cancellation
        p_eps = eps * max(abs(p[i]), 1.0)
        p_step[i] += p_eps
        q_plus = track_model(v, p_step, charge=charge)
        p_step[i] -= 2 * p_eps
        q_minus = track_model(v, p_step, charge=charge)
        diff = q_plus - q_minus
        diff[3] = wrap_angle(diff[3])
        E[:, i] = diff / (2 * p_eps)

    return q_base, D, E


def robust_inv(matrix, rcond=1e-12):
    """Safely invert a matrix with pseudo-inverse fallback if singular/ill-conditioned."""
    try:
        return np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        print(
            "Singular matrix encountered during inversion, switching to pseudo-inverse."
        )
        return np.linalg.pinv(matrix, rcond=rcond)


def billoir_vertex_fit(
    track_params, cov_matrices, v_init, max_iter=30, tol=1e-5, max_step_v=100.0
):
    v = np.array(v_init, dtype=float)
    parsed_q, parsed_V_inv, charges, track_p = [], [], [], []

    for q_raw, cov_raw in zip(track_params, cov_matrices):
        q = np.asarray(q_raw, dtype=float)
        cov = np.asarray(cov_raw, dtype=float)
        V_inv = np.diag(1.0 / cov) if cov.ndim == 1 else robust_inv(cov)

        parsed_q.append(q)
        parsed_V_inv.append(V_inv)
        charges.append(1.0 if q[2] >= 0 else -1.0)
        track_p.append(track_params_to_momentum(q))

    n_tracks = len(parsed_q)

    for _ in range(max_iter):
        A = np.zeros((3, 3))
        B = np.zeros(3)
        track_steps = []

        for i in range(n_tracks):
            q_meas, V_inv, p, chg = parsed_q[i], parsed_V_inv[i], track_p[i], charges[i]
            q_pred, D, E = compute_jacobians_numeric(v, p, charge=chg)
            delta_q = q_meas - q_pred
            delta_q[3] = wrap_angle(delta_q[3])

            E_T_V_inv = E.T @ V_inv
            W_p = robust_inv(E_T_V_inv @ E)
            G = V_inv - (V_inv @ E @ W_p @ E_T_V_inv)

            A += D.T @ G @ D
            B += D.T @ G @ delta_q
            track_steps.append((D, E_T_V_inv, W_p, delta_q))

        v_cov = robust_inv(A)
        delta_v = v_cov @ B

        # Damping: limit vertex step to prevent overshoots on displaced secondary vertices
        step_norm = np.linalg.norm(delta_v)
        if step_norm > max_step_v:
            delta_v = delta_v * (max_step_v / step_norm)

        v += delta_v

        for i, (D, E_T_V_inv, W_p, delta_q) in enumerate(track_steps):
            res = delta_q - D @ delta_v
            res[3] = wrap_angle(res[3])
            delta_p = W_p @ (E_T_V_inv @ res)

            # Damp momentum updates relative to magnitude
            dp_norm = np.linalg.norm(delta_p)
            p_norm = np.linalg.norm(track_p[i])
            if dp_norm > 2.0 * p_norm and p_norm > 1e-3:
                delta_p = delta_p * (2.0 * p_norm / dp_norm)

            track_p[i] += delta_p

        if np.linalg.norm(delta_v) < tol:
            break

    chi2 = 0.0
    for i in range(n_tracks):
        residual = parsed_q[i] - track_model(v, track_p[i], charge=charges[i])
        residual[3] = wrap_angle(residual[3])
        chi2 += float(residual.T @ parsed_V_inv[i] @ residual)

    return v, v_cov, track_p, chi2, 2 * n_tracks - 3

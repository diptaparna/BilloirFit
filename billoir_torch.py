from collections.abc import Sequence
from typing import NamedTuple
import os

import numpy as np
import torch
from torch import nn

# Speed of light constant for [mm], [GeV], [Tesla]
C: float = 0.000299792458
B_Z: float = 2.0


class BilloirFitResult(NamedTuple):
    """
    Result of a Billoir vertex fit.

    Attributes:
        v: Fitted vertex position tensor of shape (3,).
        v_cov: Fitted vertex covariance tensor of shape (3, 3).
        track_p: Fitted track 3-momentum tensor of shape (N, 3) or list of (3,) tensors.
        chi2: Total chi-squared value (scalar tensor).
        ndf: Number of degrees of freedom (scalar tensor or int), 2 * N_tracks - 3.
    """

    v: torch.Tensor
    v_cov: torch.Tensor
    track_p: torch.Tensor | list[torch.Tensor]
    chi2: torch.Tensor
    ndf: torch.Tensor | int


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """
    Normalize an angle or angular difference to the range [-pi, pi).
    """
    two_pi = float(2.0 * np.pi)
    pi = float(np.pi)
    return torch.remainder(angle + pi, two_pi) - pi


def hypot_safe(a: torch.Tensor, b: torch.Tensor, min_val: float = 1e-12) -> torch.Tensor:
    """
    Compute sqrt(a^2 + b^2) safely with a lower bound.
    """
    return torch.sqrt(torch.clamp(a * a + b * b, min=min_val**2))


def atan2_safe(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Compute atan2(y, x) with ONNX Runtime float64 compatibility.
    """
    orig_dtype = y.dtype
    if orig_dtype == torch.float64:
        return torch.atan2(y.to(torch.float32), x.to(torch.float32)).to(orig_dtype)
    return torch.atan2(y, x)


def acos_safe(x: torch.Tensor) -> torch.Tensor:
    """
    Compute acos(x) clamped to (-1, 1) with ONNX Runtime float64 compatibility.
    """
    orig_dtype = x.dtype
    if orig_dtype == torch.float64:
        return torch.acos(torch.clamp(x.to(torch.float32), -0.999999, 0.999999)).to(orig_dtype)
    return torch.acos(torch.clamp(x, -0.999999, 0.999999))


def inv3x3(m: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Analytic inversion of 3x3 matrix/batches of 3x3 matrices using Cramer's rule.
    Fully compatible with standard ONNX export and runtime.
    """
    a00, a01, a02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    a10, a11, a12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    a20, a21, a22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20

    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)

    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c01 + a02 * c02
    det_safe = torch.where(torch.abs(det) > eps, det, torch.sign(det) * eps + (det == 0).to(det.dtype) * eps)
    inv_det = 1.0 / det_safe

    r0 = torch.stack([c00 * inv_det, c10 * inv_det, c20 * inv_det], dim=-1)
    r1 = torch.stack([c01 * inv_det, c11 * inv_det, c21 * inv_det], dim=-1)
    r2 = torch.stack([c02 * inv_det, c12 * inv_det, c22 * inv_det], dim=-1)

    return torch.stack([r0, r1, r2], dim=-2)


def inv5x5(A: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Invert 5x5 matrices using Gauss-Jordan elimination.
    Fully compatible with standard ONNX export and runtime.
    """
    batch_shape = A.shape[:-2]
    I = torch.eye(5, dtype=A.dtype, device=A.device)
    for _ in batch_shape:
        I = I.unsqueeze(0)
    I = I.expand(*batch_shape, 5, 5)
    aug = torch.cat([A, I], dim=-1)
    for i in range(5):
        pivot = aug[..., i:i+1, i:i+1]
        pivot_safe = torch.where(torch.abs(pivot) > eps, pivot, torch.sign(pivot) * eps + (pivot == 0).to(pivot.dtype) * eps)
        row_i = aug[..., i:i+1, :] / pivot_safe
        rows = []
        for j in range(5):
            if j == i:
                rows.append(row_i)
            else:
                factor = aug[..., j:j+1, i:i+1]
                rows.append(aug[..., j:j+1, :] - factor * row_i)
        aug = torch.cat(rows, dim=-2)
    return aug[..., :, 5:]


def robust_inv(matrix: torch.Tensor, rcond: float = 1e-12) -> torch.Tensor:
    """
    Safely invert a matrix (3x3 or 5x5) using ONNX-compatible analytic / elimination rules,
    with fallback to torch.linalg.pinv if necessary.
    """
    if matrix.shape[-2:] == (3, 3):
        return inv3x3(matrix, eps=rcond)
    if matrix.shape[-2:] == (5, 5):
        return inv5x5(matrix, eps=rcond)
    try:
        return torch.linalg.inv(matrix)
    except (torch.linalg.LinAlgError, RuntimeError):
        return torch.linalg.pinv(matrix, rcond=rcond)


def track_model(
    v: torch.Tensor,
    p: torch.Tensor,
    charge: float | torch.Tensor = 1.0,
    c: float | torch.Tensor = C,
    b_z: float | torch.Tensor = B_Z,
) -> torch.Tensor:
    """
    Predict 5 perigee track parameters [d0, z0, qop, phi_0, theta] from vertex position,
    momentum, and particle charge in a uniform B_z magnetic field.

    Supports both single-track (p shape (3,)) and batched tracks (p shape (N, 3)).
    """
    is_1d = (p.ndim == 1)
    if is_1d:
        p = p.unsqueeze(0)

    x, y, z = v[0], v[1], v[2]
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]

    pt = torch.clamp(hypot_safe(px, py), min=1e-12)
    p_mag = hypot_safe(pt, pz)
    phi = atan2_safe(py, px)
    theta = acos_safe(pz / p_mag)

    if not isinstance(charge, torch.Tensor):
        charge_t = torch.tensor(charge, dtype=v.dtype, device=v.device).expand(p.shape[0])
    else:
        charge_t = charge.to(dtype=v.dtype, device=v.device)
        if charge_t.ndim == 0:
            charge_t = charge_t.expand(p.shape[0])

    qop = charge_t / p_mag
    c_t = torch.as_tensor(c, dtype=v.dtype, device=v.device)
    b_z_t = torch.as_tensor(b_z, dtype=v.dtype, device=v.device)
    a = -c_t * b_z_t * charge_t
    rho = a / pt
    R = 1.0 / rho

    xc = x - (py / a)
    yc = y + (px / a)
    rc = torch.clamp(hypot_safe(xc, yc), min=1e-12)

    sign_R = torch.sign(R)
    d0 = sign_R * (rc - torch.abs(R))
    phi_c = atan2_safe(yc, xc)
    phi_0 = wrap_angle(phi_c - sign_R * (float(np.pi) / 2.0))
    delta_phi = wrap_angle(phi_0 - phi)
    z0 = z + R * delta_phi * (pz / pt)

    res = torch.stack([d0, z0, qop, phi_0, theta], dim=-1)
    return res.squeeze(0) if is_1d else res


def track_params_to_momentum(q: torch.Tensor) -> torch.Tensor:
    """
    Estimate 3-momentum (px, py, pz) from the 5 perigee track parameters:
    q = [d0, z0, qop, phi, theta].

    Supports single-track (5,) or batched tracks (N, 5).
    """
    is_1d = (q.ndim == 1)
    if is_1d:
        q = q.unsqueeze(0)

    d0, z0, qop, phi, theta = q[:, 0], q[:, 1], q[:, 2], q[:, 3], q[:, 4]
    abs_qop = torch.abs(qop)
    p_mag = torch.where(
        abs_qop > 1e-12,
        1.0 / abs_qop,
        torch.as_tensor(1e12, dtype=q.dtype, device=q.device),
    )
    pt = torch.clamp(p_mag * torch.sin(theta), min=1e-12)
    px = pt * torch.cos(phi)
    py = pt * torch.sin(phi)
    pz = p_mag * torch.cos(theta)
    res = torch.stack([px, py, pz], dim=-1)
    return res.squeeze(0) if is_1d else res


def compute_jacobians_numeric(
    v: torch.Tensor,
    p: torch.Tensor,
    charge: float | torch.Tensor = 1.0,
    eps: float = 1e-6,
    c: float | torch.Tensor = C,
    b_z: float | torch.Tensor = B_Z,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute Jacobians D = dq/dv and E = dq/dp using central differences
    with angular branch-cut normalization.

    Supports single track or batched tracks.
    """
    is_1d = (p.ndim == 1)
    if is_1d:
        p = p.unsqueeze(0)

    if not isinstance(charge, torch.Tensor):
        charge_t = torch.tensor(charge, dtype=v.dtype, device=v.device).expand(p.shape[0])
    else:
        charge_t = charge.to(dtype=v.dtype, device=v.device)
        if charge_t.ndim == 0:
            charge_t = charge_t.expand(p.shape[0])

    q_base = track_model(v, p, charge=charge_t, c=c, b_z=b_z)

    D_cols = []
    for i in range(3):
        e_i = torch.zeros(3, dtype=v.dtype, device=v.device)
        e_i[i] = 1.0
        q_plus = track_model(v + eps * e_i, p, charge=charge_t, c=c, b_z=b_z)
        q_minus = track_model(v - eps * e_i, p, charge=charge_t, c=c, b_z=b_z)
        diff_v = q_plus - q_minus
        diff_phi = wrap_angle(diff_v[:, 3])
        diff_v_wrapped = torch.stack([diff_v[:, 0], diff_v[:, 1], diff_v[:, 2], diff_phi, diff_v[:, 4]], dim=-1)
        D_cols.append(diff_v_wrapped / (2.0 * eps))
    D = torch.stack(D_cols, dim=-1)

    E_cols = []
    for i in range(3):
        p_eps = eps * torch.clamp(torch.abs(p[:, i]), min=1.0)
        e_i = torch.zeros(3, dtype=p.dtype, device=p.device)
        e_i[i] = 1.0
        step = p_eps.unsqueeze(-1) * e_i.unsqueeze(0)
        q_plus = track_model(v, p + step, charge=charge_t, c=c, b_z=b_z)
        q_minus = track_model(v, p - step, charge=charge_t, c=c, b_z=b_z)
        diff_p = q_plus - q_minus
        diff_phi = wrap_angle(diff_p[:, 3])
        diff_p_wrapped = torch.stack([diff_p[:, 0], diff_p[:, 1], diff_p[:, 2], diff_phi, diff_p[:, 4]], dim=-1)
        E_cols.append(diff_p_wrapped / (2.0 * p_eps.unsqueeze(-1)))
    E = torch.stack(E_cols, dim=-1)

    if is_1d:
        return q_base.squeeze(0), D.squeeze(0), E.squeeze(0)
    return q_base, D, E


def billoir_vertex_fit(
    track_params: torch.Tensor | Sequence[Sequence[float]],
    cov_matrices: torch.Tensor | Sequence[Sequence[float] | Sequence[Sequence[float]]],
    v_init: torch.Tensor | Sequence[float] | None = None,
    max_iter: int = 30,
    tol: float = 1e-5,
    max_step_v: float = 100.0,
    eps: float = 1e-6,
    c: float | torch.Tensor = C,
    b_z: float | torch.Tensor = B_Z,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> BilloirFitResult:
    """
    Vectorized Fast Vertex Fitting using the Billoir method in PyTorch.

    Parameters:
        track_params: Sequence or Tensor of shape (N, 5) perigee parameters [d0, z0, qop, phi, theta].
        cov_matrices: Sequence or Tensor of shape (N, 5, 5) covariance matrices or (N, 5) diagonal variances.
        v_init: Initial vertex estimate [x, y, z] (default: [0.0, 0.0, 0.0]).
        max_iter: Maximum number of fit iterations (default: 30).
        tol: Convergence tolerance on vertex step norm (default: 1e-5).
        max_step_v: Maximum vertex step limit for damping (default: 100.0).
        eps: Step size for numerical Jacobians (default: 1e-6).
        c: Speed of light constant.
        b_z: Magnetic field along z in Tesla.
        dtype: Computation torch dtype (default: torch.float64).
        device: Torch device for execution (default: None, inferred from inputs).

    Returns:
        BilloirFitResult with (v, v_cov, track_p, chi2, ndf).
    """
    if isinstance(track_params, list | tuple):
        track_params_t = torch.as_tensor(np.array(track_params), dtype=dtype, device=device)
    else:
        track_params_t = torch.as_tensor(track_params, dtype=dtype, device=device)

    if isinstance(cov_matrices, list | tuple):
        cov_matrices_t = torch.as_tensor(np.array(cov_matrices), dtype=dtype, device=device)
    else:
        cov_matrices_t = torch.as_tensor(cov_matrices, dtype=dtype, device=device)

    N = track_params_t.shape[0]
    if N < 2:
        raise ValueError(f"At least 2 tracks are required for an unconstrained 3D vertex fit (got {N}).")

    if device is None:
        device = track_params_t.device

    if v_init is None:
        v = torch.zeros(3, dtype=dtype, device=device)
    else:
        v = torch.as_tensor(v_init, dtype=dtype, device=device).clone()

    c_t = torch.as_tensor(c, dtype=dtype, device=device)
    b_z_t = torch.as_tensor(b_z, dtype=dtype, device=device)

    if cov_matrices_t.ndim == 2:
        V_inv = torch.diag_embed(1.0 / cov_matrices_t)
    elif cov_matrices_t.ndim == 3:
        V_inv = inv5x5(cov_matrices_t)
    else:
        raise ValueError(f"Expected covariance matrix of shape (N, 5, 5) or (N, 5), got {cov_matrices_t.shape}")

    charges = torch.where(track_params_t[:, 2] >= 0.0, 1.0, -1.0)
    p = track_params_to_momentum(track_params_t)

    for _ in range(max_iter):
        q_pred, D, E = compute_jacobians_numeric(v, p, charge=charges, eps=eps, c=c_t, b_z=b_z_t)
        delta_q = track_params_t - q_pred
        delta_q_wrapped = torch.stack(
            [delta_q[:, 0], delta_q[:, 1], delta_q[:, 2], wrap_angle(delta_q[:, 3]), delta_q[:, 4]],
            dim=-1,
        )

        E_T = E.transpose(1, 2)
        E_T_V_inv = torch.bmm(E_T, V_inv)
        E_T_V_inv_E = torch.bmm(E_T_V_inv, E)
        W_p = inv3x3(E_T_V_inv_E)

        V_inv_E = torch.bmm(V_inv, E)
        V_inv_E_W_p = torch.bmm(V_inv_E, W_p)
        correction = torch.bmm(V_inv_E_W_p, E_T_V_inv)
        G = V_inv - correction

        D_T = D.transpose(1, 2)
        D_T_G = torch.bmm(D_T, G)
        D_T_G_D = torch.bmm(D_T_G, D)
        A = torch.sum(D_T_G_D, dim=0)

        D_T_G_delta_q = torch.bmm(D_T_G, delta_q_wrapped.unsqueeze(-1)).squeeze(-1)
        B = torch.sum(D_T_G_delta_q, dim=0)

        v_cov = inv3x3(A.unsqueeze(0)).squeeze(0)
        delta_v = torch.matmul(v_cov, B)

        step_norm = torch.linalg.norm(delta_v)
        step_scale = torch.where(
            step_norm > max_step_v,
            max_step_v / step_norm,
            torch.as_tensor(1.0, dtype=dtype, device=device),
        )
        delta_v = delta_v * step_scale
        v = v + delta_v

        D_delta_v = torch.matmul(D, delta_v)
        res = delta_q_wrapped - D_delta_v
        res_wrapped = torch.stack(
            [res[:, 0], res[:, 1], res[:, 2], wrap_angle(res[:, 3]), res[:, 4]],
            dim=-1,
        )
        E_T_V_inv_res = torch.bmm(E_T_V_inv, res_wrapped.unsqueeze(-1))
        delta_p = torch.bmm(W_p, E_T_V_inv_res).squeeze(-1)

        dp_norm = torch.linalg.norm(delta_p, dim=-1, keepdim=True)
        p_norm = torch.linalg.norm(p, dim=-1, keepdim=True)
        damp_cond = (dp_norm > 2.0 * p_norm) & (p_norm > 1e-3)
        p_scale = torch.where(
            damp_cond,
            2.0 * p_norm / torch.clamp(dp_norm, min=1e-12),
            torch.as_tensor(1.0, dtype=dtype, device=device),
        )
        delta_p = delta_p * p_scale
        p = p + delta_p

        if float(torch.linalg.norm(delta_v)) < tol:
            break

    residual = track_params_t - track_model(v, p, charge=charges, c=c_t, b_z=b_z_t)
    residual_wrapped = torch.stack(
        [residual[:, 0], residual[:, 1], residual[:, 2], wrap_angle(residual[:, 3]), residual[:, 4]],
        dim=-1,
    )
    V_inv_residual = torch.bmm(V_inv, residual_wrapped.unsqueeze(-1))
    chi2_per_track = torch.bmm(residual_wrapped.unsqueeze(1), V_inv_residual).squeeze(-1).squeeze(-1)
    chi2 = torch.sum(chi2_per_track)
    ndf = 2 * N - 3

    # Support track_p as list of tensors for backward compatibility
    track_p_list = [p[i] for i in range(N)]

    return BilloirFitResult(
        v=v,
        v_cov=v_cov,
        track_p=track_p_list,
        chi2=chi2,
        ndf=ndf,
    )


class BilloirVertexFitter(nn.Module):
    """
    PyTorch Module for Billoir vertex fitting.

    Encapsulates physical parameters and convergence hyperparameters as module buffers/attributes.
    Supports native execution and ONNX model export.
    """

    def __init__(
        self,
        c: float = C,
        b_z: float = B_Z,
        max_iter: int = 30,
        tol: float = 1e-5,
        max_step_v: float = 100.0,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.register_buffer("c", torch.tensor(c, dtype=dtype))
        self.register_buffer("b_z", torch.tensor(b_z, dtype=dtype))
        self.max_iter = max_iter
        self.tol = tol
        self.max_step_v = max_step_v
        self.eps = eps
        self.computation_dtype = dtype

    def track_model(
        self,
        v: torch.Tensor,
        p: torch.Tensor,
        charge: float | torch.Tensor = 1.0,
    ) -> torch.Tensor:
        """
        Compute predicted track parameters using the module's magnetic field and physical constants.
        """
        return track_model(v, p, charge=charge, c=self.c, b_z=self.b_z)

    def track_params_to_momentum(self, q: torch.Tensor) -> torch.Tensor:
        """
        Convert perigee track parameters to 3-momentum.
        """
        return track_params_to_momentum(q)

    def compute_jacobians_numeric(
        self,
        v: torch.Tensor,
        p: torch.Tensor,
        charge: float | torch.Tensor = 1.0,
        eps: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute numeric Jacobians D and E.
        """
        step_eps = self.eps if eps is None else eps
        return compute_jacobians_numeric(
            v, p, charge=charge, eps=step_eps, c=self.c, b_z=self.b_z
        )

    def forward(
        self,
        track_params: torch.Tensor | Sequence[Sequence[float]],
        cov_matrices: torch.Tensor | Sequence[Sequence[float] | Sequence[Sequence[float]]],
        v_init: torch.Tensor | Sequence[float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Perform vertex fit for a set of tracks.

        Parameters:
            track_params: (N, 5) perigee parameters.
            cov_matrices: (N, 5, 5) covariance matrices or (N, 5) diagonal variances.
            v_init: (3,) initial vertex estimate (optional).

        Returns:
            Tuple of (v, v_cov, track_p, chi2, ndf):
                v: (3,) fitted vertex position
                v_cov: (3, 3) fitted vertex covariance
                track_p: (N, 3) fitted track momenta
                chi2: scalar total chi-squared
                ndf: scalar degrees of freedom
        """
        if isinstance(track_params, list | tuple):
            track_params_t = torch.as_tensor(np.array(track_params), dtype=self.computation_dtype, device=self.c.device)
        else:
            track_params_t = track_params.to(dtype=self.computation_dtype, device=self.c.device)

        if isinstance(cov_matrices, list | tuple):
            cov_matrices_t = torch.as_tensor(np.array(cov_matrices), dtype=self.computation_dtype, device=self.c.device)
        else:
            cov_matrices_t = cov_matrices.to(dtype=self.computation_dtype, device=self.c.device)

        N = track_params_t.shape[0]

        if v_init is None:
            v = torch.zeros(3, dtype=self.computation_dtype, device=self.c.device)
        elif isinstance(v_init, list | tuple):
            v = torch.as_tensor(v_init, dtype=self.computation_dtype, device=self.c.device)
        else:
            v = v_init.to(dtype=self.computation_dtype, device=self.c.device)

        if cov_matrices_t.ndim == 2:
            V_inv = torch.diag_embed(1.0 / cov_matrices_t)
        else:
            V_inv = inv5x5(cov_matrices_t)

        charges = torch.where(track_params_t[:, 2] >= 0.0, 1.0, -1.0)
        p = track_params_to_momentum(track_params_t)

        for _ in range(self.max_iter):
            q_pred, D, E = compute_jacobians_numeric(
                v, p, charge=charges, eps=self.eps, c=self.c, b_z=self.b_z
            )
            delta_q = track_params_t - q_pred
            delta_q_wrapped = torch.stack(
                [delta_q[:, 0], delta_q[:, 1], delta_q[:, 2], wrap_angle(delta_q[:, 3]), delta_q[:, 4]],
                dim=-1,
            )

            E_T = E.transpose(1, 2)
            E_T_V_inv = torch.bmm(E_T, V_inv)
            E_T_V_inv_E = torch.bmm(E_T_V_inv, E)
            W_p = inv3x3(E_T_V_inv_E)

            V_inv_E = torch.bmm(V_inv, E)
            V_inv_E_W_p = torch.bmm(V_inv_E, W_p)
            correction = torch.bmm(V_inv_E_W_p, E_T_V_inv)
            G = V_inv - correction

            D_T = D.transpose(1, 2)
            D_T_G = torch.bmm(D_T, G)
            D_T_G_D = torch.bmm(D_T_G, D)
            A = torch.sum(D_T_G_D, dim=0)

            D_T_G_delta_q = torch.bmm(D_T_G, delta_q_wrapped.unsqueeze(-1)).squeeze(-1)
            B = torch.sum(D_T_G_delta_q, dim=0)

            v_cov = inv3x3(A.unsqueeze(0)).squeeze(0)
            delta_v = torch.matmul(v_cov, B)

            step_norm = torch.linalg.norm(delta_v)
            step_scale = torch.where(
                step_norm > self.max_step_v,
                self.max_step_v / step_norm,
                torch.as_tensor(1.0, dtype=self.computation_dtype, device=self.c.device),
            )
            delta_v = delta_v * step_scale
            v = v + delta_v

            D_delta_v = torch.matmul(D, delta_v)
            res = delta_q_wrapped - D_delta_v
            res_wrapped = torch.stack(
                [res[:, 0], res[:, 1], res[:, 2], wrap_angle(res[:, 3]), res[:, 4]],
                dim=-1,
            )
            E_T_V_inv_res = torch.bmm(E_T_V_inv, res_wrapped.unsqueeze(-1))
            delta_p = torch.bmm(W_p, E_T_V_inv_res).squeeze(-1)

            dp_norm = torch.linalg.norm(delta_p, dim=-1, keepdim=True)
            p_norm = torch.linalg.norm(p, dim=-1, keepdim=True)
            damp_cond = (dp_norm > 2.0 * p_norm) & (p_norm > 1e-3)
            p_scale = torch.where(
                damp_cond,
                2.0 * p_norm / torch.clamp(dp_norm, min=1e-12),
                torch.as_tensor(1.0, dtype=self.computation_dtype, device=self.c.device),
            )
            delta_p = delta_p * p_scale
            p = p + delta_p

        residual = track_params_t - track_model(v, p, charge=charges, c=self.c, b_z=self.b_z)
        residual_wrapped = torch.stack(
            [residual[:, 0], residual[:, 1], residual[:, 2], wrap_angle(residual[:, 3]), residual[:, 4]],
            dim=-1,
        )
        V_inv_residual = torch.bmm(V_inv, residual_wrapped.unsqueeze(-1))
        chi2_per_track = torch.bmm(residual_wrapped.unsqueeze(1), V_inv_residual).squeeze(-1).squeeze(-1)
        chi2 = torch.sum(chi2_per_track)
        ndf = 2 * torch.tensor(track_params_t.size(0), dtype=torch.int64, device=self.c.device) - 3

        return v, v_cov, p, chi2, ndf

    def export_onnx(
        self,
        output_path: str = "billoir_vertex_fitter.onnx",
        n_sample_tracks: int = 3,
        opset_version: int = 18,
        verify: bool = True,
    ) -> str:
        """
        Export the BilloirVertexFitter module as an ONNX model with dynamic track dimensions.

        Parameters:
            output_path: Path to the output .onnx file.
            n_sample_tracks: Number of tracks in dummy input for tracing.
            opset_version: ONNX operator set version (default: 18).
            verify: Whether to verify exported model with onnx and onnxruntime.

        Returns:
            The output path of the exported ONNX model.
        """
        export_billoir_onnx(
            self,
            output_path=output_path,
            n_sample_tracks=n_sample_tracks,
            opset_version=opset_version,
            verify=verify,
        )
        return output_path


def export_billoir_onnx(
    fitter: BilloirVertexFitter | None = None,
    output_path: str = "billoir_vertex_fitter.onnx",
    n_sample_tracks: int = 3,
    opset_version: int = 18,
    verify: bool = True,
) -> str:
    """
    Export a BilloirVertexFitter instance to ONNX format with dynamic track dimensions.

    Parameters:
        fitter: BilloirVertexFitter instance (defaults to BilloirVertexFitter()).
        output_path: Path to save the ONNX file.
        n_sample_tracks: Number of dummy tracks for model tracing.
        opset_version: Target ONNX opset version (default: 18).
        verify: Check and run validation with onnxruntime if True.

    Returns:
        The output file path.
    """
    if fitter is None:
        fitter = BilloirVertexFitter()

    fitter.eval()
    dtype = fitter.computation_dtype
    device = fitter.c.device

    dummy_track_params = torch.zeros((n_sample_tracks, 5), dtype=dtype, device=device)
    dummy_track_params[:, 2] = 1.0  # Set positive charge/momentum
    dummy_cov_matrices = torch.eye(5, dtype=dtype, device=device).unsqueeze(0).repeat(n_sample_tracks, 1, 1)
    dummy_v_init = torch.zeros(3, dtype=dtype, device=device)

    n_tracks = torch.export.Dim("n_tracks", min=1)
    dynamic_shapes = {
        "track_params": {0: n_tracks},
        "cov_matrices": {0: n_tracks},
        "v_init": None,
    }

    torch.onnx.export(
        fitter,
        (dummy_track_params, dummy_cov_matrices, dummy_v_init),
        output_path,
        input_names=["track_params", "cov_matrices", "v_init"],
        output_names=["v", "v_cov", "track_p", "chi2", "ndf"],
        dynamic_shapes=dynamic_shapes,
        opset_version=opset_version,
        dynamo=True,
    )

    if verify:
        import onnx
        import onnxruntime as ort

        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)

        sess = ort.InferenceSession(output_path)
        res = sess.run(
            None,
            {
                "track_params": dummy_track_params.cpu().numpy(),
                "cov_matrices": dummy_cov_matrices.cpu().numpy(),
                "v_init": dummy_v_init.cpu().numpy(),
            },
        )
        assert len(res) == 5, f"Expected 5 output tensors, got {len(res)}"

    return output_path


# ==========================================
# RUNNING TEST AND ONNX EXPORT
# ==========================================
if __name__ == "__main__":
    true_v = torch.tensor([0.5, -0.2, 10.0], dtype=torch.float64)
    # A mixed-charge tripod configuration with positive and negative tracks
    true_momenta = [
        torch.tensor([1.5, 0.0, 1.0], dtype=torch.float64),    # Pointing forward-right (q = +1)
        torch.tensor([-0.75, 1.3, 1.0], dtype=torch.float64),  # Pointing forward-left (q = -1)
        torch.tensor([-0.75, -1.3, 1.0], dtype=torch.float64), # Pointing backward-left (q = +1)
    ]
    true_charges = [1.0, -1.0, 1.0]

    simulated_params = []
    simulated_covs = []
    torch.manual_seed(42)

    for p_true, chg in zip(true_momenta, true_charges):
        q_true = track_model(true_v, p_true, charge=chg)

        sigmas = torch.tensor([0.002, 0.004, 0.001, 0.002, 0.002], dtype=torch.float64)
        cov = torch.diag(sigmas**2)

        q_measured = q_true + torch.randn_like(sigmas) * sigmas

        simulated_params.append(q_measured)
        simulated_covs.append(cov)

    crude_vertex_seed = [0.0, 0.0, 8.0]
    fitter = BilloirVertexFitter(max_iter=30)
    fitted_v, covariance, fitted_p, chi2, ndf = fitter(
        simulated_params, simulated_covs, crude_vertex_seed
    )

    print("--- BILLOIR TORCH FIT RESULTS ---")
    print(f"True Vertex:      {true_v.numpy()}")
    print(f"Fitted Vertex:    {fitted_v.detach().cpu().numpy()}")
    print(f"Uncertainties:   ±{torch.sqrt(torch.diag(covariance)).detach().cpu().numpy()}")
    print("-" * 33)
    print(f"Total Chi^2:      {chi2.item():.4f}")
    print(f"NDF:              {ndf.item() if isinstance(ndf, torch.Tensor) else ndf}")
    print(f"Reduced Chi^2:    {(chi2.item() / (ndf.item() if isinstance(ndf, torch.Tensor) else ndf)):.4f}")

    onnx_path = "billoir_vertex_fitter.onnx"
    print(f"\nExporting BilloirVertexFitter to ONNX model: {onnx_path} ...")
    fitter.export_onnx(onnx_path)
    print(f"Successfully exported and validated ONNX model: {onnx_path} ({os.path.getsize(onnx_path)} bytes)")

    import onnxruntime as ort
    ort_session = ort.InferenceSession(onnx_path)
    track_params_np = torch.stack(simulated_params).cpu().numpy()
    cov_matrices_np = torch.stack(simulated_covs).cpu().numpy()
    v_init_np = np.array(crude_vertex_seed, dtype=np.float64)

    ort_v, ort_cov, ort_p, ort_chi2, ort_ndf = ort_session.run(
        None,
        {
            "track_params": track_params_np,
            "cov_matrices": cov_matrices_np,
            "v_init": v_init_np,
        },
    )
    print("\n--- ONNX RUNTIME INFERENCE VERIFICATION ---")
    print(f"ORT Fitted Vertex:    {ort_v}")
    print(f"ORT Total Chi^2:      {float(ort_chi2):.4f}")
    print(f"ORT NDF:              {int(ort_ndf)}")
    print(f"Max Diff (PyTorch vs ONNX): {np.max(np.abs(fitted_v.detach().cpu().numpy() - ort_v)):.2e}")

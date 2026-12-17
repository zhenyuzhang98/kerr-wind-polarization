"""Polarized Rayleigh reflection in a semi-infinite, plane-parallel slab.

Solve the discrete transport equations for a static electron atmosphere
with no internal sources. Depth increases into the slab. Incident and
emergent directions are labeled by absolute cosines. The input is the
azimuth integral of the real coherency matrix in a common Cartesian
frame. Its trace before integration is the incident radiance.

For the physical setup see Chandrasekhar, *Radiative Transfer* (1960),
and Schnittman & Krolik (2013), arXiv:1302.3214, equations 53 and 54.
This solver uses a mode expansion and assumes elastic scattering.
"""

import numpy as np

_C = 3.0 / (8.0 * np.pi)


def _blocks(mu):
    """Azimuthally integrated projection B[X]=3/(8 pi) int P X P dphi."""
    t = mu**2
    h = 1.0 - t
    m0 = np.empty((len(mu), 2, 2))
    m0[:, 0, 0] = 0.5 * (1.0 + t * t)
    m0[:, 0, 1] = 0.5 * t * h
    m0[:, 1, 0] = t * h
    m0[:, 1, 1] = h * h
    return (
        0.75 * m0,
        (0.75 * h * (0.5 + t))[:, None, None],
        (0.75 * 0.25 * (1.0 + t) ** 2)[:, None, None],
    )


def _solve(mu, w, out, omega, B):
    n, d = B.shape[:2]
    # Metric for the first block is tr(diag(a,a,b)^2)=2a^2+b^2.
    scale = np.array([np.sqrt(2.0), 1.0]) if d == 2 else np.ones(1)
    G = B * scale[None, :, None] / scale[None, None, :]
    vals, vecs = np.linalg.eigh(G)
    if np.min(vals) <= 0.0:
        raise ValueError("nodes too close to the endpoints")
    root = (vecs * np.sqrt(vals)[:, None, :]) @ vecs.transpose(0, 2, 1)
    L = (root * np.sqrt(w)[:, None, None]).reshape(n * d, d)
    m = np.repeat(mu, d)
    # s=(j+ + j-)/2, d_flux=(j+ - j-)/2=mu s'. In rescaled variables
    # f=mu sqrt(w) G^(-1/2) scale s,  f''=M^-1 (1-2 omega L L^T) M^-1 f.
    # Use an SVD of a square root rather than a squared spectrum near omega=1.
    lam, V = np.linalg.eigh(L.T @ L)
    gap = 1.0 - 2.0 * omega * lam
    if gap.min() < -1.0e-12:
        raise ValueError("invalid quadrature or albedo")
    gap[np.abs(1.0 - 2.0 * lam) < 1.0e-12] = 1.0 - omega
    K = (V * (2.0 * omega / (1.0 + np.sqrt(np.maximum(0.0, gap))))) @ V.T
    H = np.eye(n * d) - L @ K @ L.T
    u, rates, _ = np.linalg.svd(H / m[:, None], full_matrices=False)
    if omega == 1.0 and d == 2:
        rates[-1] = 0.0  # bounded constant mode, no deep source
    s = (root @ u.reshape(n, d, n * d)) / (mu * np.sqrt(w))[:, None, None] / scale[None, :, None]
    # A mode decays as exp(-rate*tau), so j^-(0)=(1+rate*mu) s(0).
    boundary = (1.0 + m[:, None] * rates) * s.reshape(n * d, n * d)
    J = 2.0 * np.einsum("j,jab->ab", w, s)
    # The outgoing source integral gives 1/(1+rate*mu_out).
    transfer = (_C * omega) * J[None, :, :] / (1.0 + out[:, None, None] * rates)
    rhs = transfer.reshape(len(out) * d, n * d)
    return np.linalg.solve(boundary.T, rhs.T).T.reshape(len(out), d, n, d).transpose(0, 2, 1, 3)


def response(mu, weights, mu_out, omega=1.0):
    """Return K[out,in,:] for (aa,ab,ba,bb,m1,m2), including dmu weights.

    a=(xx+yy)/2, b=zz. The scalar m1 kernel acts identically on xz and yz,
    m2 on (xx-yy)/2 and xy. X_xx=a+m2diag, X_yy=a-m2diag. X is a radiance
    tensor. Project it onto the outgoing transverse plane. Multiply by the
    outgoing cosine when integrating flux. The incident cosine is already
    accounted for by the transfer solution. The default albedo is conservative.
    """
    mu, w, out = (np.asarray(x, dtype=float) for x in (mu, weights, mu_out))
    if any(x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() for x in (mu, w, out)):
        raise ValueError("expected nonempty finite 1-D arrays")
    if (
        mu.shape != w.shape
        or not np.all((mu > 0) & (mu < 1))
        or not np.all(w > 0)
        or not np.all((out >= 0) & (out <= 1))
        or not 0.0 <= omega <= 1.0
    ):
        raise ValueError("invalid cosines, weights or single-scattering albedo")
    if not np.allclose([w.sum(), w @ (mu**2)], [1.0, 1.0 / 3.0], atol=5.0e-13, rtol=0.0):
        raise ValueError("use positive quadrature on [0,1] integrating 1 and mu**2 exactly")
    blocks = [_solve(mu, w, out, omega, b).reshape(len(out), len(mu), -1) for b in _blocks(mu)]
    return np.concatenate(blocks, axis=2)

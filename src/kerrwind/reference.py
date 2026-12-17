"""Independent adaptive ray integration for validation of the Kerr disk image in G=M=c=1, signature (-+++).

Null geodesics: Gralla & Lupsasca, arXiv:1910.12881. Conserved
potentials and screen/Penrose-Walker conventions: Gelles et al.,
arXiv:2105.09440v2, Eqs. (9)-(14), (24), (29)-(33).

Numerical observer at finite r_observer uses asymptotic screen constants.
The disk extends from its ISCO to the specified outer radius.
All first physical disk intersections, including rays crossing the empty
inner hole first, are accepted. Rays stop at the first such crossing.
Polarization is perpendicular to the photon/disk-normal plane in the
Keplerian emitter frame. Stokes Q is positive along screen alpha.
To compare with the wind basis used in rays.py, negate both Q and U.
"""

import math

import numpy as np
from scipy.integrate import solve_ivp

from .disk import isco_radius


def _rhs(a, lam, eta, scale):
    c2 = a * a - eta - lam * lam
    c3 = eta + (lam - a) ** 2

    def rhs(_, state):
        u, v, y, w, phi, regular_time = state
        db = 1 - 2 * u + a * a * u * u
        sin2 = max(1 - y * y, 1e-15)
        # Past-directed Mino trajectory; v and w refer to that direction.
        dp = -(lam / sin2 + a * (2 * u - a * lam * u * u) / db)
        # D = T+r+2 log(r)-r_o-2 log(r_o), T increasing into the past.
        dt = (
            ((1 + a * a * u * u) * (1 + (a * a - a * lam) * u * u) / db - v) / (u * u)
            - 2 * v / u
            + a * lam
            - a * a * sin2
        )
        return (
            np.array(
                [
                    v,
                    c2 * u + 3 * c3 * u * u - 2 * a * a * eta * u**3,
                    w,
                    c2 * y - 2 * a * a * y**3,
                    dp,
                    dt,
                ]
            )
            / scale
        )

    return rhs


def trace_ray(
    spin,
    inclination_deg,
    screen_x,
    screen_y,
    r_outer=60.0,
    r_observer=1000.0,
    rtol=1e-7,
):
    """Return a hit dictionary or None using adaptive DOP853.

    Screen coordinates are in gravitational radii. The complex pol_phase
    is exp(2i*chi) relative to the horizontal screen axis. This routine
    includes checks on the photon and polarization four-vectors.
    """
    a = float(spin)
    rin = isco_radius(a)
    inc = math.radians(inclination_deg)
    if not 0 < inclination_deg < 90:
        raise ValueError("use 0 < inclination_deg < 90 (avoid coordinate axes)")
    if r_outer <= rin:
        raise ValueError("r_outer must exceed the ISCO radius")
    if r_observer <= 2 * r_outer:
        raise ValueError("observer must lie beyond twice the disk outer radius")
    lam = -screen_x * math.sin(inc)
    eta = screen_y**2 + (screen_x**2 - a * a) * math.cos(inc) ** 2
    if eta <= 0:  # An equatorial crossing requires nonnegative Carter eta.
        return None
    u0 = 1 / r_observer
    pot = (
        1
        + (a * a - eta - lam * lam) * u0 * u0
        + 2 * (eta + (lam - a) ** 2) * u0**3
        - a * a * eta * u0**4
    )
    if pot <= 0:
        return None
    state = np.array([u0, math.sqrt(pot), math.cos(inc), math.sin(inc) * screen_y, 0.0, 0.0])
    scale = max(math.hypot(screen_x, screen_y), 2.0)
    rhs = _rhs(a, lam, eta, scale)
    uh = 1 / ((1 + math.sqrt(1 - a * a)) * (1 + 1e-4))

    def equator(_, s):
        return s[2]

    def horizon(_, s):
        return uh - s[0]

    def escape(_, s):
        return s[0] - u0 * 0.99

    equator.terminal = horizon.terminal = escape.terminal = True
    horizon.direction = escape.direction = -1
    start = 0.0
    for crossing in range(12):
        sol = solve_ivp(
            rhs,
            (start, 30.0),
            state,
            method="DOP853",
            rtol=rtol,
            atol=rtol * 0.02,
            max_step=0.3,
            events=(equator, horizon, escape),
        )
        if not sol.success:
            raise RuntimeError(f"geodesic integration failed: {sol.message}")
        if not len(sol.t_events[0]):
            return None
        end = sol.y_events[0][0]
        r = 1 / end[0]
        if rin <= r <= r_outer:
            transfer = _emission_transfer(a, inc, screen_x, screen_y, lam, eta, end)
            transfer.update(
                r=r,
                phi=float(end[4] % (2 * np.pi)),
                delay=float(end[5] - r - 2 * np.log(r)),
                crossings_before_hit=crossing,
            )
            return transfer
        start = sol.t_events[0][0] + 1e-7
        if start >= 30:
            return None
        state = end + 1e-7 * rhs(start, end)
    raise RuntimeError("ray exceeded 12 equatorial crossings")


def _emission_transfer(a, inc, sx, sy, lam, eta, end):
    u, v, y, w, _, _ = end
    r = 1 / u
    delta = r * r - 2 * r + a * a
    gtt = -1 + 2 / r
    gtp = -2 * a / r
    gpp = r * r + a * a + 2 * a * a / r
    grr = r * r / delta
    omega = 1 / (r**1.5 + a)
    ut = 1 / math.sqrt(-(gtt + 2 * gtp * omega + gpp * omega * omega))
    uphi_cov = (gtp + gpp * omega) * ut
    emitter = np.array([ut, 0.0, 0.0, omega * ut])
    ep = (np.array([0.0, 0.0, 0.0, 1.0]) + uphi_cov * emitter) / math.sqrt(gpp + uphi_cov**2)
    er = np.array([0.0, math.sqrt(delta) / r, 0.0, 0.0])
    energy = ut * (1 - omega * lam)
    if energy <= 0:
        raise RuntimeError("nonpositive photon energy in emitter frame")
    pt = (-a * (a - lam) + (r * r + a * a) * (r * r + a * a - a * lam) / delta) / (r * r)
    pp = (-(a - lam) + a * (r * r + a * a - a * lam) / delta) / (r * r)
    # Reverse the past-directed coordinate velocities to obtain future p.
    pr = v
    ptheta = w / (r * r)
    pr_local = r / math.sqrt(delta) * pr
    pp_local = (lam - uphi_cov * energy) / math.sqrt(gpp + uphi_cov**2)
    norm = math.hypot(pr_local, pp_local)
    if norm < 1e-14:
        norm = 1e-14  # exactly normal emission has zero atmosphere polarization
    f = (pp_local * er - pr_local * ep) / norm
    ft, fr, ftheta, fp = f
    aa = (pt * fr - pr * ft) + a * (pr * fp - pp * fr)
    bb = (r * r + a * a) * (pp * ftheta - ptheta * fp) - a * (pt * ftheta - ptheta * ft)
    k1, k2 = r * aa, -r * bb
    screen_mu = -(sx + a * math.sin(inc))
    fx = sy * k2 - screen_mu * k1
    fy = sy * k1 + screen_mu * k2
    polarization = complex(fx, fy) ** 2 / (fx * fx + fy * fy)
    mu = abs(r * ptheta) / energy
    radial_pot = (
        1
        + (a * a - eta - lam * lam) * u * u
        + 2 * (eta + (lam - a) ** 2) * u**3
        - a * a * eta * u**4
    )
    angular_pot = eta + (a * a - eta - lam * lam) * y * y - a * a * y**4
    norm_p = (
        gtt * pt * pt + 2 * gtp * pt * pp + gpp * pp * pp + grr * pr * pr + r * r * ptheta * ptheta
    )
    norm_f = gtt * ft * ft + 2 * gtp * ft * fp + gpp * fp * fp + grr * fr * fr
    orthog = -ft + grr * pr * fr + lam * fp + r * r * ptheta * ftheta
    wp_norm = (k1 * k1 + k2 * k2) / (eta + (lam - a) ** 2)
    return dict(
        redshift=1 / energy,
        mu_em=float(mu),
        pol_phase=polarization,
        radial_residual=abs(v * v - radial_pot) / (1 + abs(radial_pot)),
        polar_residual=abs(w * w - angular_pot) / (1 + eta),
        null_residual=abs(norm_p) / energy**2,
        polarization_norm_residual=abs(norm_f - 1),
        polarization_orthogonality=abs(orthog) / energy,
        wp_norm_residual=abs(wp_norm - 1),
    )

"""Exact Theory of Ignorance (TOI) Information-Geometric & Droplet Primitives.

Implements the exact unnormalized Hellinger cone (delta = nu = 1/2), closed-form
surviving Droplet plausibility mass t(M_G) and barycenter predictive probabilities
on products of radius-2 Hellinger quarter-circles S^1_+(2), exact Krichevsky-Trofimov
/ CIC finite-sample code length, covariant Lorentzian (1, d) Hessian diagnostics,
and Theorem 6.1 (1+3) dimension-pincer invariants from Spacetime_From_Ignorance.pdf.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.special import gammaln


def hellinger_div_bern(p1: float, q1: float) -> float:
    """Self-dual Hellinger divergence I_{1/2}(Bern(p1) : Bern(q1)) in [0, 4].

    I_{1/2}(p : q) = 2 * ((sqrt(p0) - sqrt(q0))^2 + (sqrt(p1) - sqrt(q1))^2)
                   = 4 * (1 - sqrt(p0*q0) - sqrt(p1*q1)).
    """
    p1 = min(max(float(p1), 0.0), 1.0)
    q1 = min(max(float(q1), 0.0), 1.0)
    p0 = 1.0 - p1
    q0 = 1.0 - q1
    val = 2.0 * ((math.sqrt(p0) - math.sqrt(q0)) ** 2 + (math.sqrt(p1) - math.sqrt(q1)) ** 2)
    return max(0.0, val)


def hellinger_div_categorical(p: np.ndarray, q: np.ndarray) -> float:
    """Self-dual I_{1/2}(p : q) = 2 * sum((sqrt(p_i) - sqrt(q_i))^2) for finite measures."""
    p_arr = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    q_arr = np.maximum(np.asarray(q, dtype=np.float64), 0.0)
    diff = np.sqrt(p_arr) - np.sqrt(q_arr)
    return float(2.0 * np.dot(diff, diff))


# Precomputed 12-point Gauss-Legendre nodes & weights on [-1, 1] for exact
# cancellation-free integration of smooth Droplet integrands on [u_lo, u_hi].
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(12)


def droplet_1d_mass_and_barycenter(
    n0: int,
    n1: int,
    beta_scale: float = 1.0,
    misspec_gap: float = 0.0,
) -> Tuple[float, float, float, bool]:
    """Exact self-dual (nu = 1/2) Unnormalized Droplet on S^1_+(2) = [0, pi/2].

    eta*(phi) = [1 - (beta/2) * (misspec_gap + 4*(1 - cos(phi - phi_hat)))]_+^2
              = [margin_peak - 4*beta*sin^2((phi - phi_hat)/2)]_+^2
    with Information Metric arc element dOmega_g = 2 dphi (total length pi).
    Evaluated strictly on the analytical positive support [u_lo, u_hi] via
    cancellation-free 12-point Gauss-Legendre quadrature (exact to ~1e-15 for all n).

    Returns:
        (surviving_mass_t, barycenter_p1, horizon_half_angle, is_extinct)
    """
    n = n0 + n1
    if n <= 0:
        # Total ignorance prior pi_0 == 1 on [0, pi/2]
        return math.pi, 0.5, math.pi / 2.0, False

    beta = beta_scale * float(n)
    margin_peak = 1.0 - 0.5 * beta * misspec_gap
    if margin_peak <= 0.0:
        return 0.0, 0.5, 0.0, True

    q1 = n1 / n
    phi_hat = math.asin(math.sqrt(min(max(q1, 0.0), 1.0)))

    # Cancellation-free horizon half-angle: 4*beta*sin^2(dphi_h / 2) = margin_peak
    sin_half_sq = margin_peak / (4.0 * beta)
    if sin_half_sq >= 1.0:
        dphi_h = math.pi
    elif sin_half_sq <= 0.0:
        return 0.0, q1, 0.0, True
    else:
        dphi_h = 2.0 * math.asin(math.sqrt(sin_half_sq))

    u_lo = max(-phi_hat, -dphi_h)
    u_hi = min(0.5 * math.pi - phi_hat, dphi_h)
    if u_hi <= u_lo:
        return 0.0, q1, 0.0, True

    mid = 0.5 * (u_lo + u_hi)
    half = 0.5 * (u_hi - u_lo)
    u = mid + half * _GL_NODES
    s_half = np.sin(0.5 * u)
    margin = np.maximum(0.0, margin_peak - 4.0 * beta * (s_half * s_half))
    eta = margin * margin  # nu = 1/2 -> 1/nu = 2
    w_jac = 2.0 * half * _GL_WEIGHTS  # dOmega_g = 2 du

    mass = float(np.dot(w_jac, eta))
    if mass <= 1e-18:
        return 0.0, q1, dphi_h, True

    sin_phi = np.sin(phi_hat + u)
    num = float(np.dot(w_jac, eta * (sin_phi * sin_phi)))
    p1_bary = min(max(num / mass, 1e-9), 1.0 - 1e-9)
    return mass, float(p1_bary), float(dphi_h), False


def kt_code_length_bits(n0: int, n1: int) -> float:
    """Exact Krichevsky-Trofimov / Jeffreys Information-Metric code length in bits.

    Equals -log2 integral_0^{pi/2} (cos^2 phi)^{n0} (sin^2 phi)^{n1} (2 dphi / pi),
    whose asymptotic expansion is n H_2(q_hat) + 0.5 log2(n / 2pi) + log2(pi) + O(1/n)
    (Carlos Rodriguez's exact CIC on S^1_+(2) with Vol_g = pi, R = 0).
    """
    n = n0 + n1
    if n <= 0:
        return 0.0
    # -log(Gamma(n0+0.5)*Gamma(n1+0.5) / (Gamma(0.5)^2 * Gamma(n+1))) / ln(2)
    log_ml = (
        gammaln(n0 + 0.5)
        + gammaln(n1 + 0.5)
        - 2.0 * gammaln(0.5)
        - gammaln(n + 1.0)
    )
    return float(-log_ml / math.log(2.0))


def kt_code_length_array_bits(n0_arr: np.ndarray, n1_arr: np.ndarray) -> float:
    """Vectorized exact KT / CIC code length summed over states (in bits)."""
    n_arr = n0_arr + n1_arr
    active = n_arr > 0
    if not np.any(active):
        return 0.0
    a0 = n0_arr[active].astype(np.float64)
    a1 = n1_arr[active].astype(np.float64)
    an = n_arr[active].astype(np.float64)
    log_ml = gammaln(a0 + 0.5) + gammaln(a1 + 0.5) - math.log(math.pi) - gammaln(an + 1.0)
    return float(-np.sum(log_ml) / math.log(2.0))


@dataclass
class LorentzianConeReport:
    """Exact (1, d) Lorentzian cone diagnostics for an evolved observer manifold M_G."""

    d_active: int
    d_total: int
    log_surviving_mass_t: float
    surviving_mass_t: float
    nu: float
    causal_speed_c: float
    signature_pos: int
    signature_neg: int
    min_positive_eig: float
    max_negative_eig: float
    is_lorentzian_1_d: bool
    mean_horizon_radius: float
    any_extinct: bool
    info_volume: float


def lorentzian_cone_diagnostics(
    state_counts: Sequence[Tuple[int, int]],
    nu: float = 0.5,
    beta_scale: float = 1.0,
) -> LorentzianConeReport:
    """Compute exact unnormalized (t, theta) Lorentzian cone Hessian & signature.

    For F_nu(t, theta) = nu * (t * N(theta))^{1/nu} on M_G = prod_s S^1_+(2),
    near the empirical peak theta_hat where dN = 0 and N(theta_hat) = 1:
        d^2 F_nu / dt^2 = ((1-nu)/nu) * t^{1/nu - 2} > 0
        d^2 F_nu / dphi_s^2 = - t^{1/nu} * K_s  where K_s = 2 * beta_s * nu * 4 / 2 = 4 * beta_s * nu > 0
    (specifically N(phi) = 1 - sum_s (beta_s * nu) * I_{1/2}(phi_s : phi_hat_s),
     I_{1/2}''(0) = 4, so K_s = -d^2 N / dphi_s^2 = 4 * beta_s * nu).
    """
    d_total = len(state_counts)
    active_betas: List[float] = []
    log_t = 0.0
    horizons: List[float] = []
    any_extinct = False

    for n0, n1 in state_counts:
        mass, _, dphi_h, ext = droplet_1d_mass_and_barycenter(n0, n1, beta_scale=beta_scale)
        if ext or mass <= 0.0:
            any_extinct = True
            log_t = -math.inf
        else:
            log_t += math.log(mass)
        if n0 + n1 > 0:
            active_betas.append(beta_scale * float(n0 + n1))
            horizons.append(dphi_h)

    d_active = len(active_betas)
    c_nu = math.sqrt((1.0 - nu) / nu)
    t_val = 0.0 if any_extinct else (math.exp(max(log_t, -700.0)))

    # Evaluate exact Hessian eigenvalues at normalized reference point t_ref = 1.0, N = 1.0
    # (Sylvester signature is strictly invariant for every t > 0, N > 0; Thm 3.1).
    t_eval = max(t_val, 1e-12)
    t_pow = t_eval ** (1.0 / nu)
    t_pow_m2 = t_eval ** (1.0 / nu - 2.0)

    eig_t = ((1.0 - nu) / nu) * t_pow_m2
    eigs_theta = [-t_pow * (4.0 * b * nu) for b in active_betas]

    all_eigs = [eig_t] + eigs_theta
    n_pos = sum(1 for e in all_eigs if e > 0.0)
    n_neg = sum(1 for e in all_eigs if e < 0.0)
    max_neg = max(eigs_theta) if eigs_theta else 0.0

    return LorentzianConeReport(
        d_active=d_active,
        d_total=d_total,
        log_surviving_mass_t=float(log_t),
        surviving_mass_t=float(t_val),
        nu=nu,
        causal_speed_c=float(c_nu),
        signature_pos=n_pos,
        signature_neg=n_neg,
        min_positive_eig=float(eig_t),
        max_negative_eig=float(max_neg),
        is_lorentzian_1_d=(n_pos == 1 and n_neg == d_active and d_active >= 1),
        mean_horizon_radius=float(np.mean(horizons)) if horizons else math.pi / 2.0,
        any_extinct=any_extinct,
        info_volume=float(math.pi ** d_total),
    )


@dataclass
class PincerReport:
    """Exact Theorem 6.1 (Spacetime_From_Ignorance.pdf) invariants for spatial dim d (D = d+1)."""

    d: int
    D: int
    embedded_hellinger_deficit: float       # R(S^d(2)) - d^2/8 = d(d-2)/8 (> 0 iff d >= 3)
    attractive_hellinger: bool              # d >= 3
    weyl_propagating_modes: int             # D(D-3)/2 (> 0 iff d >= 3)
    uv_curvature_margin: int                # 4 - D (>= 0 iff d <= 3)
    uv_non_divergent: bool                  # D <= 4
    minimax_exponent_num: int               # 2D
    minimax_exponent_den: int               # D + 4
    minimax_is_integer: bool                # (2D) % (D+4) == 0 iff D == 4
    sta_pseudoscalar_sq: int                # (-1)^{d(d+3)/2}
    sta_anticommutes_vectors: bool          # d odd
    sta_chiral_elliptic: bool               # d == 3 (mod 4)
    dewitt_scale_invariant: bool            # (D+1)(D-4) == 0 iff D == 4
    passes_full_pincer: bool


def dimension_pincer_diagnostics(d: int) -> PincerReport:
    """Evaluate all exact Theorem 6.1 & Theorem 9F invariants for spatial dimension d >= 1."""
    D = d + 1
    deficit = d * (d - 2) / 8.0
    weyl = (D * (D - 3)) // 2
    uv_margin = 4 - D
    minimax_int = (2 * D) % (D + 4) == 0
    ps_pow = (d * (d + 3)) // 2
    ps_sq = -1 if (ps_pow % 2 == 1) else 1
    anticomm = (d % 2 == 1)
    chiral = (ps_sq == -1) and anticomm
    dewitt_inv = ((D + 1) * (D - 4) == 0)

    passes = (deficit > 0.0) and (weyl > 0) and (uv_margin >= 0) and minimax_int and chiral
    return PincerReport(
        d=d,
        D=D,
        embedded_hellinger_deficit=deficit,
        attractive_hellinger=(deficit > 0.0),
        weyl_propagating_modes=weyl,
        uv_curvature_margin=uv_margin,
        uv_non_divergent=(uv_margin >= 0),
        minimax_exponent_num=2 * D,
        minimax_exponent_den=D + 4,
        minimax_is_integer=minimax_int,
        sta_pseudoscalar_sq=ps_sq,
        sta_anticommutes_vectors=anticomm,
        sta_chiral_elliptic=chiral,
        dewitt_scale_invariant=dewitt_inv,
        passes_full_pincer=passes,
    )


def simplex_volume_hellinger(d: int) -> float:
    """Exact Riemannian Information-Metric volume of the d-dim Hellinger simplex S^d_+(2).

    A (d+1)-outcome categorical simplex maps isometrically via psi_i = 2*sqrt(p_i)
    onto the positive orthant of the radius-2 d-sphere S^d(2) in R^{d+1}:
        Vol(S^d_+(2)) = (1 / 2^{d+1}) * 2^d * (2 * pi^{(d+1)/2} / Gamma((d+1)/2))
                      = pi^{(d+1)/2} / Gamma((d+1)/2).
    Check: d=1 -> pi^1 / Gamma(1) = pi; d=2 -> pi^{3/2} / (sqrt(pi)/2) = 2*pi;
           d=3 -> pi^2 / 1 = pi^2.
    """
    return float(math.exp(0.5 * (d + 1) * math.log(math.pi) - gammaln(0.5 * (d + 1))))


def simplex_kt_code_length_bits(counts: np.ndarray) -> float:
    """Exact Dirichlet(1/2, ..., 1/2) Jeffreys/Information-Metric code length on S^d_+(2)."""
    c = np.asarray(counts, dtype=np.float64)
    k = len(c)
    n = float(np.sum(c))
    if n <= 0.0:
        return 0.0
    # log(Gamma(k/2) / Gamma(n + k/2)) + sum(log(Gamma(c_i + 1/2)) - log(Gamma(1/2)))
    log_ml = (
        gammaln(0.5 * k)
        - gammaln(n + 0.5 * k)
        + float(np.sum(gammaln(c + 0.5)))
        - k * gammaln(0.5)
    )
    return float(-log_ml / math.log(2.0))

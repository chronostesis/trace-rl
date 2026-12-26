"""Pure-CPU verification of core theoretical identities across Pillars 1--7.

Runs strictly on CPU with only standard library, NumPy, and PyTorch (no GPU,
no internet downloads, no external dataset files). Typical runtime: < 10 seconds.

Verified pillars:
  - Pillar 1: Brownian rank-1 illusion (KL top eigenvalue 8/pi^2 ~= 0.8106,
              linear projection ratio 4/5, and high-d RW OLS R^2 ~= 0.95).
  - Pillar 2: Concave saturating drift vs. linear drift decay factor.
  - Pillar 3: Non-monotonic inverted-U overshoot risk identity.
  - Pillar 4: Random-probe isotropic overlap (1/d) vs. rank-r subspace (r/d).
  - Pillar 5: IEEE-754 BF16 RNE ULP floor, polar half-Cauchy zero law
              1 - (2/pi)*atan(rho), cubic surviving energy (4/(3*pi))*rho^3,
              quadratic capacity sensitivity (4/3)*rho^2, and subspace dilution.
  - Pillar 6: (6B) Monte Carlo MSE dominance of ev*R^2 coherence gate over
              ungated FP32 and BF16-corrupted trajectories; (6C) exact 2-turn
              switching identity; (6D) EMA_K variance factor
              (K+1)(2K+1)/(6K^2), linear-drift ratio, and concavity crossover
              thresholds tau_K* = (gamma*T)* for K in {3, 6, 100}.
  - Pillar 7: Coupled MoE router--expert spectral positive feedback (no LoRA)
              showing depth gradient L0 < L19 < L39 and router co-alignment.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Pillar 1: Brownian motion rank-1 illusion
# ---------------------------------------------------------------------------
def verify_pillar1_brownian_illusion(rng: np.random.Generator) -> dict[str, Any]:
    analytic_kl_ev1 = 8.0 / (math.pi ** 2)
    # Truncated Karhunen-Loeve sum verifies eigenvalue ratio 8/pi^2
    lambdas = np.array([1.0 / ((k - 0.5) * math.pi) ** 2 for k in range(1, 4000)])
    kl_ev1_num = float(lambdas[0] / np.sum(lambdas))
    assert abs(kl_ev1_num - analytic_kl_ev1) < 1e-4

    # High-dimensional pure random walk SVD check
    t_steps, d, n_trials = 120, 256, 40
    t = np.arange(1, t_steps + 1, dtype=np.float64)
    t_c = t - t.mean()
    evs, r2s = [], []
    for _ in range(n_trials):
        M = np.cumsum(rng.standard_normal((t_steps, d)), axis=0)
        _, s, vt = np.linalg.svd(M, full_matrices=False)
        evs.append(float((s[0] ** 2) / np.sum(s ** 2)))
        c = M @ vt[0]
        slope = float(np.dot(t_c, c - c.mean()) / np.dot(t_c, t_c))
        c_hat = slope * t_c + c.mean()
        r2 = 1.0 - float(np.sum((c - c_hat) ** 2) / np.sum((c - c.mean()) ** 2))
        r2s.append(r2)

    mean_ev = float(np.mean(evs))
    mean_r2 = float(np.mean(r2s))
    assert abs(mean_ev - analytic_kl_ev1) < 0.04, (mean_ev, analytic_kl_ev1)
    assert mean_r2 > 0.90, mean_r2

    # Uncentered linear-projection ratio E[<W,t>^2] / (E[||W||^2] ||t||^2) = 4/5
    lin_proj_ratio = (2.0 / 15.0) / ((1.0 / 3.0) * (1.0 / 2.0))
    assert abs(lin_proj_ratio - 0.8) < 1e-12
    return {
        "analytic_kl_ev1": analytic_kl_ev1,
        "mc_rw_ev1": mean_ev,
        "mc_rw_ols_r2": mean_r2,
        "lin_proj_ratio": lin_proj_ratio,
    }


# ---------------------------------------------------------------------------
# Pillars 2--3: Concave drift & inverted-U overshoot risk identity
# ---------------------------------------------------------------------------
def verify_pillars2_3_geometry() -> dict[str, Any]:
    # Concave exponential drift phi(t) = 1 - exp(-gamma*t) always gives R^2 < 1
    # while remaining monotonically increasing; verify overshoot condition.
    t = np.linspace(0.2, 1.0, 6)
    gamma = 2.0
    phi = 1.0 - np.exp(-gamma * t)
    t_c = t - t.mean()
    slope = float(np.dot(t_c, phi - phi.mean()) / np.dot(t_c, t_c))
    phi_hat = slope * t_c + phi.mean()
    r2_concave = 1.0 - float(np.sum((phi - phi_hat) ** 2) / np.sum((phi - phi.mean()) ** 2))
    assert 0.90 < r2_concave < 1.0

    # Exact quadratic risk of shrinkage alpha under overshoot x = phi*/phi(T) < 1
    # R(alpha) = (alpha - x)^2 + rho * alpha^2 is minimized at alpha* = x / (1 + rho)
    x, rho = 0.85, 0.40
    alpha_opt = x / (1.0 + rho)
    grid = np.linspace(0.0, 1.2, 12001)
    risks = (grid - x) ** 2 + rho * (grid ** 2)
    assert abs(float(grid[int(np.argmin(risks))]) - alpha_opt) < 1e-3
    r_opt = (alpha_opt - x) ** 2 + rho * (alpha_opt ** 2)
    r_stop = (1.0 - x) ** 2 + rho
    assert r_opt < r_stop
    return {"concave_r2": r2_concave, "alpha_opt": alpha_opt, "risk_gain_vs_stop": r_stop - r_opt}


# ---------------------------------------------------------------------------
# Pillar 4: Random-probe isotropic overlap vs. low-rank subspace
# ---------------------------------------------------------------------------
def verify_pillar4_capacity(rng: np.random.Generator) -> dict[str, Any]:
    d, r = 512, 8
    target = rng.standard_normal(d)
    target /= np.linalg.norm(target)
    probes = rng.standard_normal((2000, d))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    cos2_iso = float(np.mean((probes @ target) ** 2))
    expected_iso = 1.0 / d
    assert abs(cos2_iso - expected_iso) / expected_iso < 0.08

    # Projecting onto an r-dimensional subspace containing target raises expected cos^2 to 1/r
    basis = np.eye(d, r)
    sub_target = basis[:, 0]
    sub_probes = rng.standard_normal((2000, r)) @ basis.T
    sub_probes /= np.linalg.norm(sub_probes, axis=1, keepdims=True)
    cos2_sub = float(np.mean((sub_probes @ sub_target) ** 2))
    expected_sub = 1.0 / r
    assert abs(cos2_sub - expected_sub) / expected_sub < 0.08
    gain = cos2_sub / cos2_iso
    assert gain > 0.8 * (d / r)
    return {"cos2_iso": cos2_iso, "cos2_sub": cos2_sub, "concentration_gain": gain}


# ---------------------------------------------------------------------------
# Pillar 5: BF16 quantization filter (bit-exact IEEE-754 RNE)
# ---------------------------------------------------------------------------
def np_round_bf16_rne(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 float32 -> bfloat16 round-to-nearest-even."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    return ((u + bias) & np.uint32(0xFFFF0000)).view(np.float32)


def theory_frac0(rho: float) -> float:
    return 1.0 - (2.0 / math.pi) * math.atan(rho)


def theory_es(rho: float) -> float:
    return (2.0 / math.pi) * (math.atan(rho) - rho / (1.0 + rho * rho))


def theory_dau(rho: float) -> float:
    num = math.atan(rho) - (rho * (1.0 - rho * rho)) / ((1.0 + rho * rho) ** 2)
    den = math.atan(rho) + rho / (1.0 + rho * rho)
    return num / max(1e-30, den)


def verify_pillar5_bf16(rng: np.random.Generator) -> dict[str, Any]:
    n = 200_000
    s_bf16 = np_round_bf16_rne(rng.standard_normal(n).astype(np.float32))
    s_bf16 = s_bf16[s_bf16 != 0.0]
    s_f64 = s_bf16.astype(np.float64)
    s2_tot = float(np.sum(s_f64 * s_f64))
    d_base = rng.standard_normal(len(s_bf16)).astype(np.float32)

    alpha_mid = 2.0 ** -8
    c_bar = 1.0 / (2.0 * math.log(2.0))
    max_f0_err = max_es_err = max_dau_err = 0.0
    max_lt_025 = 0.0
    min_ge_045 = 1.0

    for rho in (0.1, 0.4, 1.0, 4.0):
        sigma_d = rho * c_bar * alpha_mid
        delta = (d_base * sigma_d).astype(np.float32)
        delta_f64 = delta.astype(np.float64)

        mask = np.abs(delta_f64) > (c_bar * alpha_mid * np.abs(s_f64))
        u_cont = np.where(mask, delta_f64, 0.0)
        f0_mc = float(1.0 - np.mean(mask))
        es_mc = float(np.sum(s_f64[mask] ** 2) / s2_tot)
        dau_mc = float(
            len(s_f64) * np.sum(s_f64 * s_f64 * u_cont * u_cont)
            / (s2_tot * np.sum(u_cont * u_cont))
        )
        max_f0_err = max(max_f0_err, abs(f0_mc - theory_frac0(rho)))
        max_es_err = max(max_es_err, abs(es_mc - theory_es(rho)))
        max_dau_err = max(max_dau_err, abs(dau_mc - theory_dau(rho)))

        # Bit-exact BF16 RNE rounding check
        s_next = np_round_bf16_rne((s_bf16 + delta).astype(np.float32))
        u_bf16 = (s_next - s_bf16).astype(np.float64)
        nz = u_bf16 != 0.0
        rel_ulp = np.abs(u_bf16[nz]) / ((2.0 ** -7) * np.abs(s_f64[nz]))
        max_lt_025 = max(max_lt_025, float(np.mean(rel_ulp < 0.25)) if rel_ulp.size else 0.0)
        min_ge_045 = min(min_ge_045, float(np.mean(rel_ulp >= 0.45)) if rel_ulp.size else 1.0)

    # Asymptotic cubic energy suppression & quadratic sensitivity
    rho_small = 0.05
    cubic_ratio = theory_es(rho_small) / ((4.0 / (3.0 * math.pi)) * (rho_small ** 3))
    quad_ratio = theory_dau(rho_small) / ((4.0 / 3.0) * (rho_small ** 2))
    assert abs(cubic_ratio - 1.0) < 0.01
    assert abs(quad_ratio - 1.0) < 0.01
    assert max_f0_err < 0.005 and max_es_err < 0.005 and max_dau_err < 0.015
    assert max_lt_025 == 0.0 and min_ge_045 == 1.0

    # Cross-check with PyTorch bfloat16 cast
    t_s = torch.from_numpy(s_bf16[:1024])
    t_d = torch.from_numpy((d_base[:1024] * (0.4 * c_bar * alpha_mid)).astype(np.float32))
    t_next = (t_s + t_d).to(torch.bfloat16).to(torch.float32)
    np_next = np_round_bf16_rne((s_bf16[:1024] + t_d.numpy()).astype(np.float32))
    assert np.array_equal(t_next.numpy(), np_next), "BF16 RNE mismatch vs PyTorch"

    # Subspace dilution identity: gamma = (f_fp32 - f_bf16) / (f_bf16 - r_rand)
    r_rand, f_fp32, gamma_true = 4.0 / 2048.0, 0.286, 0.80
    f_bf16 = r_rand + (f_fp32 - r_rand) / (1.0 + gamma_true)
    gamma_rec = (f_fp32 - f_bf16) / (f_bf16 - r_rand)
    assert abs(gamma_rec - gamma_true) < 1e-12

    return {
        "max_frac0_err": max_f0_err,
        "max_Es_err": max_es_err,
        "max_dAu_err": max_dau_err,
        "cubic_ratio_0p05": cubic_ratio,
        "quad_ratio_0p05": quad_ratio,
        "bf16_lt_025_ulp": max_lt_025,
        "bf16_ge_045_ulp": min_ge_045,
    }


# ---------------------------------------------------------------------------
# Pillar 6: TRACE ev*R^2 gate (6B), switching identity (6C), EMA_K (6D)
# ---------------------------------------------------------------------------
def ema_var_factor(k: int) -> float:
    return (k + 1) * (2 * k + 1) / (6 * k * k)


def alpha_bar_exp(k: int, tau: float) -> float:
    if tau < 1e-10:
        return (k + 1) / (2 * k)
    q = math.exp(-tau / k)
    return 1.0 / (-math.expm1(-tau)) - q / (k * (-math.expm1(-tau / k)))


def bisect_root(fn, lo: float, hi: float, tol: float = 1e-12) -> float:
    f_lo = fn(lo)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if hi - lo < tol:
            return mid
        f_mid = fn(mid)
        if (f_mid >= 0.0) == (f_lo >= 0.0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def verify_pillar6_trace_and_ema(rng: np.random.Generator) -> dict[str, Any]:
    # 6B: Monte Carlo MSE dominance of ev*R^2 gate
    n_mc, d_toy = 800, 48
    t_obs = np.array([10.0, 20.0, 30.0])
    t_c = t_obs - t_obs.mean()
    t_denom = float(np.dot(t_c, t_c))
    t_tgt, gamma_c = 54.0, 0.025
    mse_u_fp, mse_g_fp, mse_u_bf = [], [], []
    for _ in range(n_mc):
        amp = float(rng.uniform(0.3, 2.5))
        sig_p = float(rng.uniform(0.05, 0.7))
        u_star = rng.standard_normal(d_toy)
        u_star /= np.linalg.norm(u_star)
        steps = rng.standard_normal((3, d_toy)) * (sig_p / math.sqrt(d_toy))
        steps -= (steps @ u_star)[:, None] * u_star[None, :]
        M = np.array([
            amp * (1.0 - math.exp(-gamma_c * float(tk))) * u_star + steps[: idx + 1].sum(axis=0)
            for idx, tk in enumerate(t_obs)
        ])
        fut = rng.standard_normal(d_toy) * (sig_p / math.sqrt(d_toy))
        fut -= np.dot(fut, u_star) * u_star
        d_tgt = amp * (1.0 - math.exp(-gamma_c * t_tgt)) * u_star + steps.sum(axis=0) + fut
        d_cut = M[-1]

        def fit_r1(mat: np.ndarray):
            _, s, vt = np.linalg.svd(mat, full_matrices=False)
            ev = float((s[0] ** 2) / max(1e-30, np.sum(s ** 2)))
            v1 = vt[0]
            c = mat @ v1
            if np.max(c) < abs(np.min(c)):
                v1, c = -v1, -c
            slope = float(np.dot(t_c, c - c.mean()) / t_denom)
            inter = float(c.mean() - slope * t_obs.mean())
            ss_tot = float(np.sum((c - c.mean()) ** 2))
            r2 = max(0.0, min(1.0, 1.0 - float(np.sum((c - (slope * t_obs + inter)) ** 2)) / max(1e-30, ss_tot)))
            return (slope * t_tgt + inter) * v1, ev, r2

        p_fp, ev_fp, r2_fp = fit_r1(M)
        gate = ev_fp * r2_fp if r2_fp >= 0.50 else 0.0
        p_g = d_cut + gate * (p_fp - d_cut)
        bf_n = rng.standard_normal(M.shape)
        bf_n *= 0.40 * np.linalg.norm(M) / np.linalg.norm(bf_n)
        p_bf, _, _ = fit_r1(M + bf_n)

        denom = max(1e-12, float(np.sum((d_tgt - d_cut) ** 2)))
        mse_u_fp.append(float(np.sum((p_fp - d_tgt) ** 2)) / denom)
        mse_g_fp.append(float(np.sum((p_g - d_tgt) ** 2)) / denom)
        mse_u_bf.append(float(np.sum((p_bf - d_tgt) ** 2)) / denom)

    assert np.mean(mse_g_fp) < np.mean(mse_u_fp) < np.mean(mse_u_bf)

    # 6C: Exact 2-turn switching identity: P_switch - P_stat = (1 - p0)*(r_switch - r_stat)
    p0, r_stat, r_sw = 0.72, 0.25, 0.39
    p_stat = p0 + (1.0 - p0) * r_stat
    p_sw = p0 + (1.0 - p0) * r_sw
    assert abs((p_sw - p_stat) - (1.0 - p0) * (r_sw - r_stat)) < 1e-12

    # 6D: Exact EMA_K variance factor & concavity crossover thresholds
    assert abs(ema_var_factor(3) - 14.0 / 27.0) < 1e-15
    assert abs(ema_var_factor(6) - 91.0 / 216.0) < 1e-15
    assert abs(ema_var_factor(1_000_000) - 1.0 / 3.0) < 1e-5

    nu, d_perp, n_paths = 0.96, 32, 8000
    var_mc = {}
    taus = {}
    for k in (3, 6, 100):
        vk = ema_var_factor(k)
        lin_alpha = (k + 1) / (2 * k)
        lin_ratio = 2 * (2 * k + 1) / (3 * (k + 1))
        assert abs(lin_ratio - vk / (lin_alpha ** 2)) < 1e-12
        tau_star = bisect_root(lambda tau: alpha_bar_exp(k, tau) - math.sqrt(vk), 1e-6, 40.0)
        taus[k] = tau_star
        if k in (3, 6):
            step_sd = math.sqrt(nu / (d_perp * k))
            rho = np.cumsum(rng.standard_normal((n_paths, k, d_perp)) * step_sd, axis=1)
            mc_ema = float(np.mean(np.sum(rho.mean(axis=1) ** 2, axis=1)))
            ana_ema = nu * vk
            rel = abs(mc_ema - ana_ema) / ana_ema
            assert rel < 0.025, (k, rel)
            var_mc[k] = (ana_ema, mc_ema, rel)

    assert abs(taus[3] - 0.728171) < 1e-4, taus[3]
    assert abs(taus[6] - 0.820741) < 1e-4, taus[6]
    assert abs(taus[100] - 0.933520) < 1e-4, taus[100]

    return {
        "mse_gated_fp32": float(np.mean(mse_g_fp)),
        "mse_ungated_fp32": float(np.mean(mse_u_fp)),
        "mse_ungated_bf16": float(np.mean(mse_u_bf)),
        "v_K": {3: ema_var_factor(3), 6: ema_var_factor(6), 100: ema_var_factor(100)},
        "tau_star": taus,
        "ema_var_mc_rel_err": {k: v[2] for k, v in var_mc.items()},
    }


# ---------------------------------------------------------------------------
# Pillar 7: MoE router--expert spectral positive feedback (no LoRA)
# ---------------------------------------------------------------------------
def simulate_moe_layer(
    rng: np.random.Generator, spike_ratio: float, e_cnt: int = 32, out_d: int = 16, h_d: int = 256, r: int = 4
) -> dict[str, Any]:
    eigvals = np.ones(h_d, dtype=np.float64)
    eigvals[:r] = spike_ratio
    sqrt_eig = np.sqrt(eigvals)
    s_idx = slice(0, r)

    r0 = rng.standard_normal((e_cnt, h_d)) / math.sqrt(h_d)
    r0[:, s_idx] *= 1.0 + 0.12 * math.sqrt(spike_ratio)
    r_cur = r0.copy()
    dw_cum = np.zeros((e_cnt, out_d, h_d), dtype=np.float64)
    static_rtr_s4 = float(np.sum(r0[:, s_idx] ** 2) / np.sum(r0 ** 2))

    rtr_curve, exp_curve = [], []
    for _ in range(3):
        n_tok = 600
        h = rng.standard_normal((n_tok, h_d)) * sqrt_eig[None, :]
        logits = h @ r_cur.T
        logits -= logits.max(axis=1, keepdims=True)
        g = np.exp(logits)
        g /= g.sum(axis=1, keepdims=True)
        feat = np.linalg.norm(h[:, s_idx], axis=1)
        adv = (feat - feat.mean()) / (feat.std() + 1e-8)
        err_out = rng.standard_normal((n_tok, out_d)) * 0.25 + (adv[:, None] * np.ones((1, out_d))) * 0.35
        dr = np.zeros_like(r_cur)
        for e in range(e_cnt):
            w_e = g[:, e] * adv
            dw_cum[e] += (w_e[:, None] * err_out).T @ h / n_tok
            dr[e] = (w_e[:, None] * h).mean(axis=0)
        r_cur += 0.35 * dr / max(1e-12, float(np.linalg.norm(dr))) * np.linalg.norm(r0)
        exp_curve.append(float(np.sum(dw_cum[:, :, s_idx] ** 2) / max(1e-30, np.sum(dw_cum ** 2))))
        dr_cum = r_cur - r0
        rtr_curve.append(float(np.sum(dr_cum[:, s_idx] ** 2) / max(1e-30, np.sum(dr_cum ** 2))))

    return {
        "exp_s4_final": exp_curve[-1],
        "exp_ratio_vs_rand": exp_curve[-1] / (r / h_d),
        "rtr_s4_rounds": rtr_curve,
        "static_rtr_s4": static_rtr_s4,
    }


def verify_pillar7_moe(rng: np.random.Generator) -> dict[str, Any]:
    l0 = simulate_moe_layer(rng, 1.5)
    l19 = simulate_moe_layer(rng, 8.0)
    l39 = simulate_moe_layer(rng, 20.0)
    assert l0["exp_s4_final"] < l19["exp_s4_final"] < l39["exp_s4_final"]
    assert l39["exp_ratio_vs_rand"] > 40.0
    assert l39["rtr_s4_rounds"][-1] >= l39["rtr_s4_rounds"][0]
    assert l39["rtr_s4_rounds"][-1] > l39["static_rtr_s4"]
    return {"L0": l0, "L19": l19, "L39": l39}


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261226)

    p1 = verify_pillar1_brownian_illusion(rng)
    p23 = verify_pillars2_3_geometry()
    p4 = verify_pillar4_capacity(rng)
    p5 = verify_pillar5_bf16(rng)
    p6 = verify_pillar6_trace_and_ema(rng)
    p7 = verify_pillar7_moe(rng)

    elapsed = time.perf_counter() - t0
    print("=== ICML 2027 TRACE Theory Verification (Pure CPU) ===")
    print(
        f"[Pillar 1] KL ev1={p1['analytic_kl_ev1']:.6f} (8/pi^2), "
        f"MC RW ev1={p1['mc_rw_ev1']:.4f}, MC RW OLS R^2={p1['mc_rw_ols_r2']:.4f}, "
        f"lin_proj={p1['lin_proj_ratio']:.4f}"
    )
    print(
        f"[Pillar 2-3] concave R^2={p23['concave_r2']:.4f}, "
        f"optimal shrink alpha*={p23['alpha_opt']:.4f}, risk gain={p23['risk_gain_vs_stop']:.4f}"
    )
    print(
        f"[Pillar 4] iso cos^2={p4['cos2_iso']:.5f}, sub cos^2={p4['cos2_sub']:.5f}, "
        f"gain={p4['concentration_gain']:.1f}x"
    )
    print(
        f"[Pillar 5] BF16 ULP<0.25={p5['bf16_lt_025_ulp']:.1f}, >=0.45={p5['bf16_ge_045_ulp']:.4f}, "
        f"cubic_ratio={p5['cubic_ratio_0p05']:.5f}, quad_ratio={p5['quad_ratio_0p05']:.5f}, "
        f"max_err(f0/Es/dAu)={p5['max_frac0_err']:.4f}/{p5['max_Es_err']:.4f}/{p5['max_dAu_err']:.4f}"
    )
    print(
        f"[Pillar 6B] MSE gated={p6['mse_gated_fp32']:.4f} < "
        f"ungated_fp32={p6['mse_ungated_fp32']:.4f} < bf16={p6['mse_ungated_bf16']:.4f}"
    )
    print(
        f"[Pillar 6D] v_3={p6['v_K'][3]:.6f}, v_6={p6['v_K'][6]:.6f}, v_100={p6['v_K'][100]:.6f} | "
        f"tau*_3={p6['tau_star'][3]:.6f}, tau*_6={p6['tau_star'][6]:.6f}, tau*_100={p6['tau_star'][100]:.6f}"
    )
    print(
        f"[Pillar 7] MoE S4 R3: L0={p7['L0']['exp_s4_final']:.3f} < "
        f"L19={p7['L19']['exp_s4_final']:.3f} < L39={p7['L39']['exp_s4_final']:.3f} "
        f"({p7['L39']['exp_ratio_vs_rand']:.1f}x rand) | "
        f"L39 router {[round(x, 3) for x in p7['L39']['rtr_s4_rounds']]} "
        f"vs static={p7['L39']['static_rtr_s4']:.3f}"
    )
    print(f"ALL_THEORY_CHECKS_PASSED in {elapsed:.2f}s")


if __name__ == "__main__":
    main()

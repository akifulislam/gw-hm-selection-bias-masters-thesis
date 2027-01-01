#!/usr/bin/env python3

# %% Verified ASD Audit & Pre-Build Validation Gates (1A & 1B)
import os
import time

import astropy.constants as const
import astropy.units as u
import lalsimulation as lalsim
import numpy as np

from hm_core import (
	ANT_ET_TRI,
	ANT_L_SHAPE,
	D_L_REF_M,
	GRID_CACHE_V2,
	M_DET_GRID,
	Q_GRID,
	R_EVAL_GRID,
	TRAPEZOID,
	W_QUAD_SORTED,
	adaptive_df_det_v2,
	bns_range_mpc,
	fd_waveform_1gpc,
	git_commit_or_tag,
	inv_psd_on,
	load_verified_asds,
	survival_from_rho2,
	utc_now_iso,
)

FORCE_REBUILD_V2 = False
N_IOTA_MATCHED = 11  # Matched Gauss-Legendre nodes for XAS and XHM (15 for camera-ready check)
N_PHI_HM = 6         # Resolves azimuthal interference up to |Delta m| <= 5


def run_prebuild_gates(asds):
	print("=== Verified Distinct Official ASDs ===")
	for lbl, is_et, flo in [("O4", False, 10.0), ("Aplus", False, 10.0), ("ETD", True, 2.0)]:
		fn = asds[lbl]
		print(
			f"  {lbl:5s} | {fn.source:32s} | sha={fn.sha256[:12]} | "
			f"ASD(200Hz)={float(fn(200.0)):.3e} | BNS~{bns_range_mpc(fn, is_et, flo):6.1f} Mpc"
		)
		
	# Gate 1A: Exact 2D L-shape antenna bank vs 1D Finn CDF (single-mode (2,2))
	pp_L, xx_L, _ = ANT_L_SHAPE
	gl_n, gl_w = np.polynomial.legendre.leggauss(15)
	cis, wis = 0.5 * (gl_n + 1.0), 0.5 * gl_w
	r_fracs = np.linspace(0.05, 0.95, 19)
	p_exact = np.zeros_like(r_fracs)
	for ci, wi in zip(cis, wis):
		w2 = pp_L * ((1.0 + ci**2) / 2.0) ** 2 + xx_L * ci**2
		p_exact += wi * np.array([np.mean(w2 >= rf**2) for rf in r_fracs])
	p_finn = 1.0 - np.searchsorted(W_QUAD_SORTED, r_fracs, side="left") / len(W_QUAD_SORTED)
	max_diff_1a = float(np.max(np.abs(p_exact - p_finn)))
	print(f"\n[Gate 1A] Exact L-shape vs Finn CDF max |diff| = {max_diff_1a:.4f}")
	assert max_diff_1a < 0.015, f"Gate 1A failed: {max_diff_1a:.4f}"
	
	# Gate 1B: IMRPhenomXAS is phi_c-invariant; IMRPhenomXHM modulates h_+ at q=0.167, iota=75 deg
	f_lo = max(asds["O4"].f_min, 10.0)
	df_b = adaptive_df_det_v2(100.0, 0.167, f_lo)
	phis = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
	for aname, expect_var in [("IMRPhenomXAS", False), ("IMRPhenomXHM", True)]:
		obj = lalsim.GetApproximantFromString(aname)
		snrs = []
		for ph in phis:
			fr, hp, _ = fd_waveform_1gpc(100.0, 0.167, np.deg2rad(75.0), ph, f_lo, 512.0, df_b, obj)
			snrs.append(np.sqrt(4.0 * np.sum(np.abs(hp) ** 2 * inv_psd_on(fr, asds["O4"])) * df_b))
		spread = float(np.max(snrs) - np.min(snrs))
		print(f"[Gate 1B] {aname:12s} phi_c SNR spread = {spread:.3e}")
		if expect_var:
			assert spread > 0.1, f"Gate 1B expected XHM modulation, got {spread:.3e}"
		else:
			assert spread < 1e-10, f"Gate 1B expected XAS invariance, got {spread:.3e}"
			
	# ET-D 3-arm analytic moment ratio check (2.2500 exact)
	ratio_et = float(np.mean(ANT_ET_TRI[0]) / np.mean(ANT_L_SHAPE[0]))
	print(f"[ET-D Moments] <pp>_ET / <pp>_L = {ratio_et:.4f} (analytic = 2.2500)")
	assert abs(ratio_et - 2.25) < 0.08, f"Unexpected ET-D antenna ratio: {ratio_et:.4f}"
	
	
# %% Build Distance-Scaled p_det Cubes & Save Provenance-Stamped NPZ
def build_pdet_cubes_v2(asds):
	t0 = time.time()
	n_m, n_q, n_r = len(M_DET_GRID), len(Q_GRID), len(R_EVAL_GRID)
	dets = ("O4", "Aplus", "ETD")
	tiers = ("FC", "XAS", "XHM")
	cubes = {f"{d}_{w}": np.zeros((n_m, n_q, n_r), dtype=np.float32) for d in dets for w in tiers}
	rms_cubes = {f"{d}_{w}": np.zeros((n_m, n_q), dtype=np.float32) for d in dets for w in tiers}
	
	gl_n, gl_w = np.polynomial.legendre.leggauss(N_IOTA_MATCHED)
	ci_grid, wi_grid = 0.5 * (gl_n + 1.0), 0.5 * gl_w
	phi_hm = np.linspace(0.0, 2.0 * np.pi, N_PHI_HM, endpoint=False)
	
	approx_xas = lalsim.GetApproximantFromString("IMRPhenomXAS")
	approx_xhm = lalsim.GetApproximantFromString("IMRPhenomXHM")
	
	# Pass 1: O4-high + A+ share one 10 Hz waveform evaluation
	pp_L, xx_L, px_L = ANT_L_SHAPE
	f_lo_ligo = max(asds["O4"].f_min, asds["Aplus"].f_min, 10.0)
	print(f"\nBuilding O4 + A+ v2 grids ({n_m}x{n_q}={n_m*n_q} pts, n_iota={N_IOTA_MATCHED}, n_phi={N_PHI_HM})...")
	for im, m_det in enumerate(M_DET_GRID):
		f_max_dyn = min(2048.0, max(256.0, 6.0 * (1.76e4 / m_det)))
		for iq, q in enumerate(Q_GRID):
			df = adaptive_df_det_v2(m_det, q, f_lo_ligo)
			eta = q / (1.0 + q) ** 2
			mc_det = m_det * eta**0.6
			t_mc = (const.G * mc_det * u.Msun / const.c**3).to(u.s).value
			
			# Tier 0: FINDCHIRP
			f_isco = (const.c**3 / (6.0**1.5 * np.pi * const.G * m_det * u.Msun)).to(u.Hz).value
			if f_isco > f_lo_ligo:
				fg = np.geomspace(f_lo_ligo, f_isco, 1500)
				h_opt = (
					np.sqrt(5.0 / 24.0) * np.pi ** (-2.0 / 3.0)
					* (const.c.value / D_L_REF_M) * t_mc ** (5.0 / 6.0) * fg ** (-7.0 / 6.0)
				)
				for dtag in ("O4", "Aplus"):
					r_opt = np.sqrt(4.0 * TRAPEZOID((h_opt**2) * inv_psd_on(fg, asds[dtag]), fg))
					if r_opt > 0.0:
						cubes[f"{dtag}_FC"][im, iq] = (
							1.0 - np.searchsorted(W_QUAD_SORTED, R_EVAL_GRID / r_opt, side="left") / len(W_QUAD_SORTED)
						)
						rms_cubes[f"{dtag}_FC"][im, iq] = 0.4 * r_opt
						
			# Tier 2: IMRPhenomXAS (exact (2,2) scaling on identical ci_grid)
			freqs, hp0, _ = fd_waveform_1gpc(m_det, q, 0.0, 0.0, f_lo_ligo, f_max_dyn, df, approx_xas)
			i_o4 = inv_psd_on(freqs, asds["O4"])
			i_ap = inv_psd_on(freqs, asds["Aplus"])
			pp0_o4 = 4.0 * np.sum((np.abs(hp0) ** 2) * i_o4) * df
			pp0_ap = 4.0 * np.sum((np.abs(hp0) ** 2) * i_ap) * df
			r2_acc = {"O4": 0.0, "Aplus": 0.0}
			for ci, wi in zip(ci_grid, wi_grid):
				ang = pp_L * ((1.0 + ci**2) / 2.0) ** 2 + xx_L * ci**2
				for dtag, r2 in (("O4", ang * pp0_o4), ("Aplus", ang * pp0_ap)):
					survival_from_rho2(r2, wi, cubes[f"{dtag}_XAS"][im, iq], r_grid=R_EVAL_GRID)
					r2_acc[dtag] += wi * float(np.mean(r2))
			for dtag in ("O4", "Aplus"):
				rms_cubes[f"{dtag}_XAS"][im, iq] = np.sqrt(r2_acc[dtag])
				
			# Tier 3: IMRPhenomXHM on matched ci_grid + N_PHI_HM phi_c grid
			r2_acc = {"O4": 0.0, "Aplus": 0.0}
			for ci, wi in zip(ci_grid, wi_grid):
				iota = float(np.arccos(ci))
				wj = wi / len(phi_hm)
				for ph in phi_hm:
					_, hp, hc = fd_waveform_1gpc(m_det, q, iota, ph, f_lo_ligo, f_max_dyn, df, approx_xhm)
					hp2, hc2 = np.abs(hp) ** 2, np.abs(hc) ** 2
					repx = np.real(hp * np.conj(hc))
					for dtag, invs in (("O4", i_o4), ("Aplus", i_ap)):
						pp = 4.0 * np.sum(hp2 * invs) * df
						xx = 4.0 * np.sum(hc2 * invs) * df
						px = 4.0 * np.sum(repx * invs) * df
						r2 = pp_L * pp + xx_L * xx + px_L * px
						survival_from_rho2(r2, wj, cubes[f"{dtag}_XHM"][im, iq], r_grid=R_EVAL_GRID)
						r2_acc[dtag] += wj * float(np.mean(r2))
			for dtag in ("O4", "Aplus"):
				rms_cubes[f"{dtag}_XHM"][im, iq] = np.sqrt(r2_acc[dtag])
				
		if (im + 1) % 5 == 0 or im == n_m - 1:
			print(f"  O4+A+ row {im+1:2d}/{n_m} ({m_det:6.1f} Msun) | {time.time()-t0:.1f}s")
			
	# Pass 2: ET-D (3-arm 60-deg triangle; f_low = 2 Hz for M_det >= 150 Msun)
	pp_E, xx_E, px_E = ANT_ET_TRI
	print(f"\nBuilding ET-D v2 grid ({n_m}x{n_q}={n_m*n_q} pts)...")
	for im, m_det in enumerate(M_DET_GRID):
		f_lo_et = max(asds["ETD"].f_min, 2.0 if m_det >= 150.0 else 5.0)
		f_max_dyn = min(2048.0, max(256.0, 6.0 * (1.76e4 / m_det)))
		for iq, q in enumerate(Q_GRID):
			df = adaptive_df_det_v2(m_det, q, f_lo_et)
			eta = q / (1.0 + q) ** 2
			mc_det = m_det * eta**0.6
			t_mc = (const.G * mc_det * u.Msun / const.c**3).to(u.s).value
			
			f_isco = (const.c**3 / (6.0**1.5 * np.pi * const.G * m_det * u.Msun)).to(u.Hz).value
			if f_isco > f_lo_et:
				fg = np.geomspace(f_lo_et, f_isco, 1500)
				h_opt = (
					np.sqrt(5.0 / 24.0) * np.pi ** (-2.0 / 3.0)
					* (const.c.value / D_L_REF_M) * t_mc ** (5.0 / 6.0) * fg ** (-7.0 / 6.0)
				)
				r_opt2 = 4.0 * TRAPEZOID((h_opt**2) * inv_psd_on(fg, asds["ETD"]), fg)
				r2_fc = 0.0
				for ci, wi in zip(ci_grid, wi_grid):
					r2 = r_opt2 * (pp_E * ((1.0 + ci**2) / 2.0) ** 2 + xx_E * ci**2)
					survival_from_rho2(r2, wi, cubes["ETD_FC"][im, iq], r_grid=R_EVAL_GRID)
					r2_fc += wi * float(np.mean(r2))
				rms_cubes["ETD_FC"][im, iq] = np.sqrt(r2_fc)
				
			freqs, hp0, _ = fd_waveform_1gpc(m_det, q, 0.0, 0.0, f_lo_et, f_max_dyn, df, approx_xas)
			i_et = inv_psd_on(freqs, asds["ETD"])
			pp0_et = 4.0 * np.sum((np.abs(hp0) ** 2) * i_et) * df
			r2_xa = 0.0
			for ci, wi in zip(ci_grid, wi_grid):
				r2 = (pp_E * ((1.0 + ci**2) / 2.0) ** 2 + xx_E * ci**2) * pp0_et
				survival_from_rho2(r2, wi, cubes["ETD_XAS"][im, iq], r_grid=R_EVAL_GRID)
				r2_xa += wi * float(np.mean(r2))
			rms_cubes["ETD_XAS"][im, iq] = np.sqrt(r2_xa)
			
			r2_xh = 0.0
			for ci, wi in zip(ci_grid, wi_grid):
				iota = float(np.arccos(ci))
				wj = wi / len(phi_hm)
				for ph in phi_hm:
					_, hp, hc = fd_waveform_1gpc(m_det, q, iota, ph, f_lo_et, f_max_dyn, df, approx_xhm)
					pp = 4.0 * np.sum((np.abs(hp) ** 2) * i_et) * df
					xx = 4.0 * np.sum((np.abs(hc) ** 2) * i_et) * df
					px = 4.0 * np.sum(np.real(hp * np.conj(hc)) * i_et) * df
					r2 = pp_E * pp + xx_E * xx + px_E * px
					survival_from_rho2(r2, wj, cubes["ETD_XHM"][im, iq], r_grid=R_EVAL_GRID)
					r2_xh += wj * float(np.mean(r2))
			rms_cubes["ETD_XHM"][im, iq] = np.sqrt(r2_xh)
			
		if (im + 1) % 5 == 0 or im == n_m - 1:
			print(f"  ET-D  row {im+1:2d}/{n_m} ({m_det:6.1f} Msun) | {time.time()-t0:.1f}s")
			
	assert not np.array_equal(cubes["O4_XHM"], cubes["Aplus_XHM"]), "O4 and A+ cubes came out identical!"
	os.makedirs(os.path.dirname(GRID_CACHE_V2), exist_ok=True)
	np.savez_compressed(
		GRID_CACHE_V2,
		M_DET_GRID=M_DET_GRID,
		Q_GRID=Q_GRID,
		R_EVAL_GRID=R_EVAL_GRID,
		n_iota=np.array(N_IOTA_MATCHED),
		n_phi=np.array(N_PHI_HM),
		o4_src=np.array(asds["O4"].source),
		aplus_src=np.array(asds["Aplus"].source),
		etd_src=np.array(asds["ETD"].source),
		o4_sha256=np.array(asds["O4"].sha256),
		aplus_sha256=np.array(asds["Aplus"].sha256),
		etd_sha256=np.array(asds["ETD"].sha256),
		git_commit=np.array(git_commit_or_tag()),
		lalsim_version=np.array(getattr(lalsim, "__version__", "unknown")),
		created_utc=np.array(utc_now_iso()),
		**cubes,
		**{f"rms_{k}": v for k, v in rms_cubes.items()},
	)
	print(f"\nCached -> {GRID_CACHE_V2} ({os.path.getsize(GRID_CACHE_V2)/1024**2:.2f} MB) in {time.time()-t0:.1f}s")
	
	
# %% Post-Build Orthogonality Audit & Entry Point
def audit_cached_grid(grid_path=GRID_CACHE_V2):
	with np.load(grid_path, allow_pickle=False) as g:
		print(f"\n=== Grid Audit: {grid_path} (n_iota={g['n_iota']}, n_phi={g['n_phi']}) ===")
		for dtag in ("O4", "Aplus", "ETD"):
			rr = g[f"rms_{dtag}_XHM"] / np.maximum(g[f"rms_{dtag}_XAS"], 1e-12)
			print(f"  RMS(XHM)/RMS(XAS) [{dtag:5s}]: min={rr.min():.4f}, median={np.median(rr):.4f}, max={rr.max():.4f}")
			assert rr.min() >= 0.9999, f"Orthogonality violation in {dtag}: {rr.min():.4f}"
			
			
def main():
	asds = load_verified_asds()
	if FORCE_REBUILD_V2 or not os.path.exists(GRID_CACHE_V2):
		run_prebuild_gates(asds)
		build_pdet_cubes_v2(asds)
	else:
		print(f"Loaded existing cache: {GRID_CACHE_V2} (set FORCE_REBUILD_V2=True to rebuild)")
	audit_cached_grid(GRID_CACHE_V2)
	
	
if __name__ == "__main__":
	main()
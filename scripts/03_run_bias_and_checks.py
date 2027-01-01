#!/usr/bin/env python3

# %% Config & Selection-Bias Convolution (rho_th = 8 & 12, w_000 -> CSV)
import csv
import os
import urllib.request

import astropy.units as u
import h5py
import numpy as np
from scipy.stats import wasserstein_distance

from hm_core import (
	ANT_ET_TRI,
	ANT_L_SHAPE,
	ART_DIR,
	COSMO,
	DISTILLED_DIR,
	GRID_CACHE_V2,
	GWTC3_DIR,
	MASK_M60_FLAT,
	MASK_Q03_FLAT,
	MODELS,
	MSSFR_CACHE_V2,
	MSSFR_ORDER,
	MT2D,
	MT_H_C,
	MT_H_EDGES,
	Q2D,
	Q_H_C,
	Q_H_EDGES,
	Z_RD_MAX,
	Z_VT_MAX,
	adaptive_df_det_v2,
	build_network_ant,
	eval_pdet_on_z,
	eval_spin_pdet,
	fd_modes_custom,
	js_divergence_bits,
	load_pdet_interpolators,
	load_verified_asds,
	make_z_shell,
	mode_overlap_cos,
	precompute_2d_pdet_cells,
	snr_hp,
	td_all_fd,
	trapz_weights,
)

FETCH_GWTC3_IF_MISSING = False   # Set True for Path C auto-download (~148 MB)
RUN_WAVEFORM_TIEBREAKER = True
RUN_NONSEP_CHECK = True
RUN_NETWORK_SPIN_CONV = True

os.makedirs(ART_DIR, exist_ok=True)


def run_w000_bias_tables(bounds, interps, z_vt, z_rd, dL_rd, sw_rd):
	cat_hist = {}
	for tag in MODELS:
		with np.load(os.path.join(DISTILLED_DIR, f"COMPAS_BBH_{tag}_distilled.npz"), allow_pickle=False) as d:
			m1, m2 = d["m1_bh"].astype(np.float64), d["m2_bh"].astype(np.float64)
			mt, q = m1 + m2, m2 / np.maximum(m1, 1e-12)
			w0 = d["wi_w_000"].astype(np.float64)
			r0_tot = float(np.sum(w0))
			H, _, _ = np.histogram2d(mt, q, bins=(MT_H_EDGES, Q_H_EDGES), weights=w0)
			nz_i, nz_j = np.nonzero(H > 0.0)
			r_mods = [str(x) for x in d["r_grid_models"]]
			ir0 = r_mods.index("R_000")
			zr_raw = d["z_int_per_model"][ir0]
			rr_raw = d["R_int_per_z"][ir0]
			ok_r = np.isfinite(zr_raw) & np.isfinite(rr_raw)
			R_eval = np.interp(z_rd, np.concatenate(([0.0], zr_raw[ok_r])), np.concatenate(([r0_tot], rr_raw[ok_r])))
			cat_hist[tag] = (nz_i, nz_j, MT2D[nz_i, nz_j], Q2D[nz_i, nz_j], H[nz_i, nz_j] / np.sum(H), sw_rd * R_eval)
			
	csv_rows = []
	for rho_th in (8.0, 12.0):
		print(f"\n=== 6-Model Selection Bias (rho_th={rho_th:.0f}, w_000 | VT z<=2.49/4.0/12.0, Rdet z<=2.49) ===")
		print(f"{'Det':>5s} | {'Mod':>3s} | {'VT_FC':>7s} | {'VT_XAS':>7s} | {'VT_XHM':>7s} | {'dR/R FC':>8s} | {'dR/R XAS':>8s} | {'Mt>=60':>7s} | {'q<=0.3':>7s} | {'Rdet<2.49':>9s} | {'Djs(Mt)':>8s} | {'Djs(q)':>8s} | {'W1(Mt)':>6s}")
		print("-" * 124)
		for tag in MODELS:
			nz_i, nz_j, m_nz, q_nz, p0_nz, rate_shell = cat_hist[tag]
			m60, q03 = m_nz >= 60.0, q_nz <= 0.30
			for dtag in ("O4", "Aplus", "ETD"):
				z_v, dL_v, sw_v = z_vt[dtag]
				ent, p_mt, p_q = {}, {}, {}
				for wtag in ("FC", "XAS", "XHM"):
					pv = eval_pdet_on_z(interps, bounds, dtag, wtag, m_nz, q_nz, z_v, dL_v, rho_th)
					vt_c = p0_nz * np.sum(pv * sw_v[None, :], axis=1)
					ent[f"VT_{wtag}"] = float(np.sum(vt_c))
					ent[f"VT_m60_{wtag}"] = float(np.sum(vt_c[m60]))
					ent[f"VT_q03_{wtag}"] = float(np.sum(vt_c[q03]))
					
					pr = eval_pdet_on_z(interps, bounds, dtag, wtag, m_nz, q_nz, z_rd, dL_rd, rho_th)
					rd_c = p0_nz * np.sum(pr * rate_shell[None, :], axis=1)
					ent[f"Rd_{wtag}"] = float(np.sum(rd_c))
					p_mt[wtag] = np.bincount(nz_i, weights=rd_c, minlength=len(MT_H_C))
					p_q[wtag] = np.bincount(nz_j, weights=rd_c, minlength=len(Q_H_C))
					
				b_fc = 100.0 * (ent["VT_XHM"] / max(ent["VT_FC"], 1e-30) - 1.0)
				b_xa = 100.0 * (ent["VT_XHM"] / max(ent["VT_XAS"], 1e-30) - 1.0)
				b_m60 = 100.0 * (ent["VT_m60_XHM"] / max(ent["VT_m60_XAS"], 1e-30) - 1.0)
				b_q03 = 100.0 * (ent["VT_q03_XHM"] / max(ent["VT_q03_XAS"], 1e-30) - 1.0)
				djs_m = js_divergence_bits(p_mt["XAS"], p_mt["XHM"])
				djs_q = js_divergence_bits(p_q["XAS"], p_q["XHM"])
				w1_m = float(wasserstein_distance(MT_H_C, MT_H_C, u_weights=p_mt["XAS"], v_weights=p_mt["XHM"])) if p_mt["XAS"].sum() > 0 else np.nan
				print(
					f"{dtag:>5s} | {tag:>3s} | {ent['VT_FC']:7.2f} | {ent['VT_XAS']:7.2f} | {ent['VT_XHM']:7.2f} | "
					f"{b_fc:+7.2f}% | {b_xa:+7.2f}% | {b_m60:+6.2f}% | {b_q03:+6.2f}% | "
					f"{ent['Rd_XHM']:9.1f} | {djs_m:8.2e} | {djs_q:8.2e} | {w1_m:6.2f}"
				)
				csv_rows.append({
					"rho_th": rho_th, "detector": dtag, "model": tag,
					"VT_FC": ent["VT_FC"], "VT_XAS": ent["VT_XAS"], "VT_XHM": ent["VT_XHM"],
					"bias_FC_pct": b_fc, "bias_XAS_pct": b_xa,
					"bias_m60_pct": b_m60, "bias_q03_pct": b_q03,
					"Rdet_XHM_z249": ent["Rd_XHM"],
					"Djs_Mt_bits": djs_m, "Djs_q_bits": djs_q, "W1_Mt_Msun": w1_m,
				})
				
	csv_path = os.path.join(ART_DIR, "bias_summary_w000.csv")
	with open(csv_path, "w", newline="") as fh:
		wr = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
		wr.writeheader()
		wr.writerows(csv_rows)
	print(f"Saved -> {csv_path}")
	
	
# %% Full 7-MSSFR Bracket -> cache/mssfr_bracket_v2.npz
def run_mssfr_bracket(bounds, interps, z_vt, z_rd, dL_rd, sw_rd, rho_th=8.0):
	vt_kern, rd_kern = {}, {}
	for dtag in ("O4", "Aplus", "ETD"):
		z_v, dL_v, sw_v = z_vt[dtag]
		for wtag in ("FC", "XAS", "XHM"):
			vt_kern[(dtag, wtag)] = np.sum(precompute_2d_pdet_cells(interps, bounds, dtag, wtag, z_v, dL_v, rho_th) * sw_v[None, :], axis=1)
			rd_kern[(dtag, wtag)] = precompute_2d_pdet_cells(interps, bounds, dtag, wtag, z_rd, dL_rd, rho_th)
			
	shape = (3, len(MODELS), len(MSSFR_ORDER))
	R0 = np.full((len(MODELS), len(MSSFR_ORDER)), np.nan)
	b_FC, b_XAS, b_m60, b_q03, Rdet_XHM = (np.full(shape, np.nan) for _ in range(5))
	
	print(f"\n=== MSSFR Bracket Summary (rho_th={rho_th:.0f}, 7 kept MSSFRs) ===")
	print(f"{'Mod':>3s} | {'Det':>5s} | {'R0 min..max':>15s} | {'Astro x':>7s} | {'b_XAS [min, 000, max]':>24s} | {'b_q03 [min, max]':>17s} | {'b_FC range':>17s} | {'O4/bundled':>10s}")
	print("-" * 116)
	for im, tag in enumerate(MODELS):
		with np.load(os.path.join(DISTILLED_DIR, f"COMPAS_BBH_{tag}_distilled.npz"), allow_pickle=False) as d:
			m1, m2 = d["m1_bh"].astype(np.float64), d["m2_bh"].astype(np.float64)
			mt, q = m1 + m2, m2 / np.maximum(m1, 1e-12)
			kept = set(str(k) for k in d["mssfr_wi_kept_keys"])
			all_k = [str(k) for k in d["mssfr_all_keys"]]
			r_mods = [str(k) for k in d["r_grid_models"]]
			bundled_Rd = {k: float(v) for k, v in zip(all_k, d["tot_R_det"])}
			
			for iw, wk in enumerate(MSSFR_ORDER):
				if wk not in kept:
					continue
				w = d[f"wi_{wk}"].astype(np.float64)
				r0 = float(np.sum(w))
				if r0 <= 0.0:
					continue
				R0[im, iw] = r0
				H, _, _ = np.histogram2d(mt, q, bins=(MT_H_EDGES, Q_H_EDGES), weights=w)
				p0 = H.ravel() / float(np.sum(H))
				ir = r_mods.index("R_" + wk.split("_", 1)[1])
				zr_raw, rr_raw = d["z_int_per_model"][ir], d["R_int_per_z"][ir]
				ok_r = np.isfinite(zr_raw) & np.isfinite(rr_raw)
				R_z = np.interp(z_rd, np.concatenate(([0.0], zr_raw[ok_r])), np.concatenate(([r0], rr_raw[ok_r])))
				rs = sw_rd * R_z
				for idet, dtag in enumerate(("O4", "Aplus", "ETD")):
					vt = {wt: p0 * vt_kern[(dtag, wt)] for wt in ("FC", "XAS", "XHM")}
					b_FC[idet, im, iw] = 100.0 * (vt["XHM"].sum() / max(vt["FC"].sum(), 1e-30) - 1.0)
					b_XAS[idet, im, iw] = 100.0 * (vt["XHM"].sum() / max(vt["XAS"].sum(), 1e-30) - 1.0)
					b_m60[idet, im, iw] = 100.0 * (vt["XHM"][MASK_M60_FLAT].sum() / max(vt["XAS"][MASK_M60_FLAT].sum(), 1e-30) - 1.0)
					b_q03[idet, im, iw] = 100.0 * (vt["XHM"][MASK_Q03_FLAT].sum() / max(vt["XAS"][MASK_Q03_FLAT].sum(), 1e-30) - 1.0)
					Rdet_XHM[idet, im, iw] = float(np.sum(p0 * (rd_kern[(dtag, "XHM")] @ rs)))
					
			r0_row = R0[im]
			astro_x = np.nanmax(r0_row) / np.nanmin(r0_row)
			for idet, dtag in enumerate(("O4", "Aplus", "ETD")):
				bx, bq, bf = b_XAS[idet, im], b_q03[idet, im], b_FC[idet, im]
				cmp_s = f"{Rdet_XHM[0, im, 0]/bundled_Rd['w_000']:.3f}x" if idet == 0 else "   -   "
				print(
					f"{tag:>3s} | {dtag:>5s} | {np.nanmin(r0_row):6.1f}..{np.nanmax(r0_row):6.1f} | {astro_x:6.1f}x | "
					f"[{np.nanmin(bx):+5.2f}, {bx[0]:+5.2f}, {np.nanmax(bx):+5.2f}]% | "
					f"[{np.nanmin(bq):+5.2f}, {np.nanmax(bq):+5.2f}]% | "
					f"[{np.nanmin(bf):+5.1f}, {np.nanmax(bf):+5.1f}]% | {cmp_s:>10s}"
				)
				
	np.savez_compressed(
		MSSFR_CACHE_V2,
		models=np.array(MODELS), mssfr=np.array(MSSFR_ORDER), dets=np.array(["O4", "Aplus", "ETD"]),
		R0=R0, b_FC=b_FC, b_XAS=b_XAS, b_m60=b_m60, b_q03=b_q03, Rdet_XHM=Rdet_XHM,
	)
	print(f"Saved -> {MSSFR_CACHE_V2}")
	
	
# %% (3,+-2) Mode Sign Audit & Cross-Approximant Tie-Breaker (XHM vs HM vs THM vs SEOBNRv4HM)
def run_mode_tiebreaker(asds):
	print("\n=== (2,+-2) vs (3,+-2) Inner-Product Sign: XHM (+-m) vs HM (+m only) [M=386.8, q=1.00, ET-D] ===")
	df_e = adaptive_df_det_v2(386.8, 1.00, 2.0)
	for aname, mirror in (("IMRPhenomXHM", True), ("IMRPhenomHM", False)):
		for ilbl, iota in (("face (0 deg)", 0.0), ("edge (90 deg)", 0.5 * np.pi)):
			fr, h22, _ = fd_modes_custom(386.8, 1.00, iota, 0.0, 2.0, 256.0, df_e, [(2, 2)], aname, mirror_neg=mirror)
			_, h32, _ = fd_modes_custom(386.8, 1.00, iota, 0.0, 2.0, 256.0, df_e, [(3, 2)], aname, mirror_neg=mirror)
			_, hsum, _ = fd_modes_custom(386.8, 1.00, iota, 0.0, 2.0, 256.0, df_e, [(2, 2), (3, 2)], aname, mirror_neg=mirror)
			c12, ar = mode_overlap_cos(fr, h22, h32, df_e, asds["ETD"])
			print(f"  {aname:12s} | {ilbl:13s} | ||h22||={snr_hp(fr,h22,df_e,asds['ETD']):7.2f} | ||h32||/||h22||={ar:.4f} | cos={c12:+.4f} | ||22+32||={snr_hp(fr,hsum,df_e,asds['ETD']):7.2f}")
			
	print("\n=== Non-(3,2) Agreement Across 3 Families [M=200.0, q=1.00, O4, f_lo=15 Hz] ===")
	for lbl, kind, val in [
		("XHM [(2,+-2)]", "fd_xhm", [(2, 2)]),
		("XHM [all except (3,2)]", "fd_xhm", [(2, 2), (2, 1), (3, 3), (4, 4)]),
		("XHM [all incl (3,2)]", "fd_xhm", None),
		("IMRPhenomTHM [all]", "td", "IMRPhenomTHM"),
		("SEOBNRv4HM [all]", "td", "SEOBNRv4HM"),
	]:
		if kind == "fd_xhm":
			fr, hpf, _ = fd_modes_custom(200.0, 1.00, 0.0, 0.0, 15.0, 512.0, 0.25, val, "IMRPhenomXHM", True)
			_, hpe, _ = fd_modes_custom(200.0, 1.00, 0.5 * np.pi, 0.0, 15.0, 512.0, 0.25, val, "IMRPhenomXHM", True)
			df_u = 0.25
		else:
			fr, hpf, df_u = td_all_fd(200.0, 1.00, 0.0, 15.0, 512.0, 1.0 / 2048.0, val)
			_, hpe, _ = td_all_fd(200.0, 1.00, 0.5 * np.pi, 15.0, 512.0, 1.0 / 2048.0, val)
		print(f"  {lbl:24s} | face={snr_hp(fr,hpf,df_u,asds['O4']):6.2f} | edge={snr_hp(fr,hpe,df_u,asds['O4']):6.2f}")
	
	
# %% GWTC-3 (zenodo.5636816, v1 Nov 2021) Mechanism B & Confounding Audit
def _ensure_gwtc3_file(fname):
	dest = os.path.join(GWTC3_DIR, fname)
	if os.path.exists(dest) and os.path.getsize(dest) > 5_000:
		return dest
	if not FETCH_GWTC3_IF_MISSING:
		return None
	os.makedirs(GWTC3_DIR, exist_ok=True)
	url = f"https://zenodo.org/records/5636816/files/{fname}?download=1"
	print(f"Downloading v1 (5636816): {fname} ...")
	req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
	with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
		for blk in iter(lambda: resp.read(1024 * 1024), b""):
			out.write(blk)
	if fname.endswith(".hdf5"):
		with open(dest, "rb") as fh:
			assert fh.read(4) == b"\x89HDF", f"{dest} is not a valid HDF5 file!"
	return dest


def run_gwtc3_mechanism_b():
	bbh_p = _ensure_gwtc3_file("o1+o2+o3_bbhpop_real+semianalytic-LIGO-T2100377-v2.hdf5")
	imbh_p = _ensure_gwtc3_file("o1+o2+o3_imbhpop_real+semianalytic-LIGO-T2100377-v2.hdf5")
	if bbh_p is None or imbh_p is None:
		print("\n[SKIP] GWTC-3 HDF5 files not found in data/gwtc3/ (set FETCH_GWTC3_IF_MISSING=True to download).")
		return
	
	print("\n=== GWTC-3 imbhpop pycbc_bbh Mechanism B & Confounding Check (O3, |chi_eff|<=0.3, 12<=rho<20) ===")
	with h5py.File(imbh_p, "r") as f:
		inj = f["injections"]
		o3 = np.array(["o3" in n.lower() for n in inj["name"][:].astype(str)])
		for p in ("pycbc_bbh", "pycbc_hyperbank", "gstlal", "mbta", "cwb"):
			ai = inj[f"ifar_{p}"][o3]
			print(f"  schema {p:15s} | finite={int(np.sum(np.isfinite(ai))):6d}, >0={int(np.sum(np.nan_to_num(ai)>0)):6d}")
		m1, m2, z = inj["mass1_source"][o3], inj["mass2_source"][o3], inj["redshift"][o3]
		mt_d = (m1 + m2) * (1.0 + z)
		q = np.minimum(m1, m2) / np.maximum(m1, m2)
		s1z, s2z = inj["spin1z"][o3], inj["spin2z"][o3]
		chi = (np.maximum(m1, m2) * s1z + np.minimum(m1, m2) * s2z) / np.maximum(m1 + m2, 1e-12)
		rho = inj["optimal_snr_net"][o3]
		fpb = np.nan_to_num(inj["ifar_pycbc_bbh"][o3], nan=0.0, posinf=1e30, neginf=0.0) > 1.0
		
	for lo_m, hi_m in [(200.0, 300.0), (300.0, 400.0), (400.0, 550.0)]:
		print(f"  M_det [{lo_m:.0f}, {hi_m:.0f}) Msun:")
		for lo_q, hi_q in [(0.05, 0.30), (0.30, 0.55), (0.55, 0.80), (0.80, 1.01)]:
			mk = (np.abs(chi) <= 0.3) & (rho >= 12.0) & (rho < 20.0) & (mt_d >= lo_m) & (mt_d < hi_m) & (q >= lo_q) & (q < hi_q)
			print(f"    q[{lo_q:.2f},{hi_q:.2f}) | N={int(mk.sum()):4d} | f={np.mean(fpb[mk]):.3f} | <M_det>={np.mean(mt_d[mk]):5.1f} | <chi>={np.mean(chi[mk]):+.3f} | <rho>={np.mean(rho[mk]):5.2f}")
			
	print("\n=== GWTC-3 bbhpop Fixed M_det [80, 140) Msun (O3, |chi_eff|<=0.3, 10<=rho<16) ===")
	with h5py.File(bbh_p, "r") as f:
		inj = f["injections"]
		o3 = np.array(["o3" in n.lower() for n in inj["name"][:].astype(str)])
		m1, m2, z = inj["mass1_source"][o3], inj["mass2_source"][o3], inj["redshift"][o3]
		mt_d = (m1 + m2) * (1.0 + z)
		q = np.minimum(m1, m2) / np.maximum(m1, m2)
		s1z, s2z = inj["spin1z"][o3], inj["spin2z"][o3]
		chi = (np.maximum(m1, m2) * s1z + np.minimum(m1, m2) * s2z) / np.maximum(m1 + m2, 1e-12)
		rho = inj["optimal_snr_net"][o3]
		fpb = np.nan_to_num(inj["ifar_pycbc_bbh"][o3], nan=0.0, posinf=1e30, neginf=0.0) > 1.0
		fgl = np.nan_to_num(inj["ifar_gstlal"][o3], nan=0.0, posinf=1e30, neginf=0.0) > 1.0
	for lo_q, hi_q in [(0.05, 0.30), (0.30, 0.55), (0.55, 0.80), (0.80, 1.01)]:
		mk = (np.abs(chi) <= 0.3) & (rho >= 10.0) & (rho < 16.0) & (mt_d >= 80.0) & (mt_d < 140.0) & (q >= lo_q) & (q < hi_q)
		print(f"    q[{lo_q:.2f},{hi_q:.2f}) | N={int(mk.sum()):4d} | pycbc_bbh={np.mean(fpb[mk]):.3f} | gstlal={np.mean(fgl[mk]):.3f} | <M_det>={np.mean(mt_d[mk]):5.1f} | <rho>={np.mean(rho[mk]):5.2f}")
		
		
# %% Non-Separable (M_tot, q, Z, t_d) Coupling & Delay-Time Audit
def run_nonseparable_check(bounds, interps):
	SFRD_A, SFRD_B, SFRD_C, SFRD_D = 0.01, 2.77, 2.9, 4.7
	MU_Z0, MU_Z_SLOPE, SIGMA_LNZ = 0.035, -0.23, 0.39
	z_age_grid = np.concatenate(([0.0], np.geomspace(1e-3, 15.0, 600)))
	t_age_gyr = COSMO.age(z_age_grid).to(u.Gyr).value
	t_sf_min = float(COSMO.age(10.0).to(u.Gyr).value)
	z_sl = np.array([0.05, 0.3, 0.7, 1.2, 2.0, 2.4875])
	t_m_sl = COSMO.age(z_sl).to(u.Gyr).value
	dL_sl = COSMO.luminosity_distance(z_sl).to(u.Gpc).value
	dv_sl = COSMO.differential_comoving_volume(z_sl).to(u.Gpc**3 / u.sr).value * 4.0 * np.pi
	sw_sl = (dv_sl / (1.0 + z_sl)) * trapz_weights(z_sl)
	rng = np.random.default_rng(42)
	
	print("\n=== Non-Separable (M_tot, q, Z, t_d) vs Separable Check (O4 & ET-D, rho_th=8) ===")
	for tag in ("A", "O", "S"):
		with np.load(os.path.join(DISTILLED_DIR, f"COMPAS_BBH_{tag}_distilled.npz"), allow_pickle=False) as d:
			m1, m2 = d["m1_bh"].astype(np.float64), d["m2_bh"].astype(np.float64)
			mt, q = m1 + m2, m2 / np.maximum(m1, 1e-12)
			Z1 = d["Z1"].astype(np.float64)
			td = 1e-3 * (d["t_form_Myr"].astype(np.float64) + d["t_c_Myr"].astype(np.float64))
			w_sw, w0 = d["w_sw"].astype(np.float64), d["wi_w_000"].astype(np.float64)
			ir0 = [str(x) for x in d["r_grid_models"]].index("R_000")
			zr_raw, rr_raw = d["z_int_per_model"][ir0], d["R_int_per_z"][ir0]
			ok_r = np.isfinite(zr_raw) & np.isfinite(rr_raw)
			R_ref = np.interp(z_sl, zr_raw[ok_r], rr_raw[ok_r])
			
		heavy = mt >= 75.0
		rest = np.flatnonzero(~heavy)
		pick = rng.choice(rest, size=min(250_000, len(rest)), replace=False)
		idx = np.concatenate((np.flatnonzero(heavy), pick))
		ws = w_sw[idx].copy()
		ws[int(np.sum(heavy)):] *= len(rest) / max(len(pick), 1)
		mt_s, q_s, Z_s, td_s = mt[idx], q[idx], Z1[idx], td[idx]
		
		wt_z = np.zeros((len(idx), len(z_sl)))
		for iz, tm in enumerate(t_m_sl):
			tf = tm - td_s
			ok = tf > t_sf_min
			zf = np.interp(tf[ok], t_age_gyr[::-1], z_age_grid[::-1])
			sfr = SFRD_A * ((1.0 + zf) ** SFRD_B) / (1.0 + ((1.0 + zf) / SFRD_C) ** SFRD_D)
			mu_ln = np.log(np.maximum(MU_Z0 * 10.0 ** (MU_Z_SLOPE * zf), 1e-12)) - 0.5 * SIGMA_LNZ**2
			pz = np.exp(-0.5 * ((np.log(np.maximum(Z_s[ok], 1e-12)) - mu_ln) / SIGMA_LNZ) ** 2) / (SIGMA_LNZ * np.sqrt(2.0 * np.pi))
			wt_z[ok, iz] = ws[ok] * sfr * pz
			
		rn = np.sum(wt_z, axis=0)
		corr = float(np.corrcoef(rn / max(rn[0], 1e-30), R_ref / max(R_ref[0], 1e-30))[0, 1])
		H_sep, _, _ = np.histogram2d(mt, q, bins=(MT_H_EDGES, Q_H_EDGES), weights=w0)
		p_sep = H_sep.ravel() / np.sum(H_sep)
		for dtag in ("O4", "ETD"):
			pa = precompute_2d_pdet_cells(interps, bounds, dtag, "XAS", z_sl, dL_sl, 8.0)
			ph = precompute_2d_pdet_cells(interps, bounds, dtag, "XHM", z_sl, dL_sl, 8.0)
			rs_s = sw_sl * R_ref
			da_s, dh_s = np.sum((p_sep[:, None] * pa) * rs_s[None, :], axis=1), np.sum((p_sep[:, None] * ph) * rs_s[None, :], axis=1)
			da_n = np.zeros(len(p_sep))
			dh_n = np.zeros(len(p_sep))
			for iz in range(len(z_sl)):
				Hz, _, _ = np.histogram2d(mt_s, q_s, bins=(MT_H_EDGES, Q_H_EDGES), weights=wt_z[:, iz])
				pz_c = Hz.ravel()
				da_n += sw_sl[iz] * pz_c * pa[:, iz]
				dh_n += sw_sl[iz] * pz_c * ph[:, iz]
			print(
				f"  {tag} | {dtag:3s} | Sep={100*(dh_s.sum()/da_s.sum()-1):+5.2f}% | "
				f"NonSep={100*(dh_n.sum()/da_n.sum()-1):+5.2f}% | R(z) corr={corr:.4f}"
			)
			
			
# %% Coherent Network (H1/HL/HLV), Spin/XPHM & Quadrature Convergence
def run_network_spin_and_conv(asds):
	print("\n=== Coherent Network Check (O4-high, non-spinning) ===")
	ants = [("H1(r=8)", build_network_ant(["H1"]), 8.0),
			("HL(r=12)", build_network_ant(["H1", "L1"]), 12.0),
			("HLV(r=12)", build_network_ant(["H1", "L1", "V1"]), 12.0)]
	for m_t, q_t, dL_t in [(150.0, 0.24, 2.2), (386.8, 1.00, 3.0)]:
		for lbl, ant_n, rho_n in ants:
			pa, ra = eval_spin_pdet(m_t, q_t, rho_n * dL_t, asds["O4"], ant_n, (0, 0, 0, 0, 0, 0), "IMRPhenomXAS", n_phi=1)
			ph, rh = eval_spin_pdet(m_t, q_t, rho_n * dL_t, asds["O4"], ant_n, (0, 0, 0, 0, 0, 0), "IMRPhenomXHM", n_phi=4)
			print(f"  M={m_t:5.1f}, q={q_t:.2f} | {lbl:9s} | XAS={pa:.4f} | XHM={ph:.4f} | dP={ph-pa:+.4f}")
			
	print("\n=== Precession Check (IMRPhenomXPHM full sphere vs aligned XAS/XHM) ===")
	for lbl, m_t, q_t, r_t, afn, ant_n, is_et in [
		("O4", 120.0, 0.25, 18.0, asds["O4"], ANT_L_SHAPE, False),
		("ET-D", 386.8, 0.24, 300.0, asds["ETD"], ANT_ET_TRI, True),
	]:
		pxp, rxp = eval_spin_pdet(m_t, q_t, r_t, afn, ant_n, (0.5, 0.0, 0.2, 0.0, 0.0, 0.0), "IMRPhenomXPHM", n_iota=11, n_phi=4, full_sphere=True, is_et=is_et)
		print(f"  [{lbl:4s}] M={m_t:5.1f}, q={q_t:.2f}, r={r_t:5.1f} | XPHM chi1=(0.5,0,0.2) p_det={pxp:.4f} (rms={rxp:.1f})")
	
	print("\n=== Quadrature Convergence Audit (IMRPhenomXHM) ===")
	for lbl, m_t, q_t, r_t, afn, ant_n, is_et in [
		("ET-D", 386.8, 1.00, 541.7, asds["ETD"], ANT_ET_TRI, True),
		("ET-D", 307.9, 0.16, 400.0, asds["ETD"], ANT_ET_TRI, True),
		("O4", 120.0, 0.24, 18.0, asds["O4"], ANT_L_SHAPE, False),
		("O4", 486.0, 1.00, 27.6, asds["O4"], ANT_L_SHAPE, False),
	]:
		vals = {
			(ni, np_): eval_spin_pdet(m_t, q_t, r_t, afn, ant_n, (0, 0, 0, 0, 0, 0), "IMRPhenomXHM", n_iota=ni, n_phi=np_, is_et=is_et)[0]
			for ni, np_ in ((7, 4), (11, 6), (15, 10))
		}
		print(f"  {lbl:4s} (M={m_t:5.1f}, q={q_t:.2f}) | (7,4)={vals[(7,4)]:.5f} | (11,6)={vals[(11,6)]:.5f} | (15,10)={vals[(15,10)]:.5f} | diff(11-15)={vals[(11,6)]-vals[(15,10)]:+.5f}")
	
	
def main():
	bounds, interps, _, meta = load_pdet_interpolators(GRID_CACHE_V2)
	print("Loaded grid metadata:", meta)
	z_vt = {d: make_z_shell(zm, n_z=70 if zm < 5 else 90) for d, zm in Z_VT_MAX.items()}
	z_rd, dL_rd, sw_rd = make_z_shell(Z_RD_MAX, n_z=64)
	
	run_w000_bias_tables(bounds, interps, z_vt, z_rd, dL_rd, sw_rd)
	run_mssfr_bracket(bounds, interps, z_vt, z_rd, dL_rd, sw_rd, rho_th=8.0)
	
	if RUN_NONSEP_CHECK:
		run_nonseparable_check(bounds, interps)
	run_gwtc3_mechanism_b()
	
	if RUN_WAVEFORM_TIEBREAKER or RUN_NETWORK_SPIN_CONV:
		asds = load_verified_asds()
		if RUN_WAVEFORM_TIEBREAKER:
			run_mode_tiebreaker(asds)
		if RUN_NETWORK_SPIN_CONV:
			run_network_spin_and_conv(asds)
			
			
if __name__ == "__main__":
	main()
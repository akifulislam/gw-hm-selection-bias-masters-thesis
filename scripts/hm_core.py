#!/usr/bin/env python3

# %% Imports, Repository Constants & Grid Definitions
import hashlib
import os
import subprocess
from datetime import datetime, timezone

import astropy.constants as const
import astropy.units as u
import lal
import lalsimulation as lalsim
import numpy as np
from astropy.cosmology import Planck18
from scipy.interpolate import RegularGridInterpolator

# NumPy 1.x / 2.x compatible trapezoidal integrator
TRAPEZOID = getattr(np, "trapezoid", np.trapz)
COSMO = Planck18
D_L_REF_M = (1.0 * u.Gpc).to(u.m).value

# Model & cache paths
MODELS = ["A", "K", "D", "L", "O", "S"]
MODEL_LABELS = {
	"A": "A (Fiducial)",
	"K": "K (Optimistic CE)",
	"D": r"D ($\beta=0.75$)",
	"L": "L (Rapid SN)",
	"O": "O (no PISN)",
	"S": r"S ($f_{\mathrm{WR}}=0.1$)",
}
MODEL_COLORS = {
	"A": "#111827",
	"K": "#0072B2",
	"D": "#009E73",
	"L": "#CC79A7",
	"O": "#D55E00",
	"S": "#E69F00",
}
MSSFR_ORDER = ["w_000", "w_313", "w_312", "w_112", "w_113", "w_122", "w_231"]

ASD_DIR = "data/asds"
DISTILLED_DIR = "cache/compas_distilled"
GWTC3_DIR = "data/gwtc3"
FIG_DIR = "figures"
ART_DIR = "artifacts"
GRID_CACHE_V2 = "cache/pdet_grids_2022_v2.npz"
MSSFR_CACHE_V2 = "cache/mssfr_bracket_v2.npz"

ASD_SPECS = {
	"O4": (os.path.join(ASD_DIR, "aligo_O4high.txt"), 0, 1, 10.0),
	"Aplus": (os.path.join(ASD_DIR, "AplusDesign.txt"), 0, 1, 10.0),
	"ETD": (os.path.join(ASD_DIR, "ET-0000A-18.txt"), 0, -1, 2.0),
}

# Distance-scaled 3D cube axes (covers M_tot_src up to 177 Msun out to z = 12.5)
M_DET_GRID = np.geomspace(8.0, 2400.0, 26)
Q_GRID = np.array([0.06, 0.10, 0.16, 0.24, 0.35, 0.50, 0.68, 0.84, 1.00])
R_EVAL_GRID = np.geomspace(0.05, 5000.0, 260)

# Detector redshift integration bounds
Z_VT_MAX = {"O4": 2.4875, "Aplus": 4.0, "ETD": 12.0}
Z_RD_MAX = 2.4875  # Bundled COMPAS R_int_per_z domain (no extrapolation)

# 2D population histogram grid for exact weighted convolution
MT_H_EDGES = np.linspace(4.0, 184.0, 61)   # 3 Msun bins
Q_H_EDGES = np.linspace(0.04, 1.00, 25)    # 0.04 bins
MT_H_C = 0.5 * (MT_H_EDGES[:-1] + MT_H_EDGES[1:])
Q_H_C = 0.5 * (Q_H_EDGES[:-1] + Q_H_EDGES[1:])
MT2D, Q2D = np.meshgrid(MT_H_C, Q_H_C, indexing="ij")
MASK_M60_FLAT = MT2D.ravel() >= 60.0
MASK_Q03_FLAT = Q2D.ravel() <= 0.30


# %% Provenance, File-Only ASD Loader (atol=0 Guard) & BNS Range
def sha256_file(path):
	h = hashlib.sha256()
	with open(path, "rb") as fh:
		for blk in iter(lambda: fh.read(1024 * 1024), b""):
			h.update(blk)
	return h.hexdigest()


def git_commit_or_tag():
	try:
		out = subprocess.check_output(
			["git", "rev-parse", "--short", "HEAD"],
			stderr=subprocess.DEVNULL,
			text=True,
		).strip()
		return out or "unknown"
	except Exception:
		return "manual-upload"
	
	
def utc_now_iso():
	return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_asd_file(path, col_f=0, col_asd=1, f_min=10.0):
	"""Load an official strain ASD file with log-log interpolation and strict bounds."""
	if not os.path.isfile(path):
		raise FileNotFoundError(
			f"Missing official ASD file: {path} (analytic fallbacks are disabled)."
		)
	raw = np.loadtxt(path)
	if raw.ndim != 2 or raw.shape[1] < 2:
		raise ValueError(f"Unexpected ASD table shape {raw.shape} in {path}")
	f = raw[:, col_f].astype(np.float64)
	asd = raw[:, col_asd].astype(np.float64)
	ok = np.isfinite(f) & np.isfinite(asd) & (f > 0.0) & (asd > 0.0)
	f, asd = f[ok], asd[ok]
	order = np.argsort(f)
	f, asd = f[order], asd[order]
	log_f = np.log(f)
	log_asd = np.log(asd)
	f_lo_valid = max(float(f_min), float(f[0]))
	f_hi_valid = float(f[-1])
	
	def _eval(freqs):
		fq = np.asarray(freqs, dtype=np.float64)
		out = np.full(fq.shape, np.inf, dtype=np.float64)
		m = np.isfinite(fq) & (fq >= f_lo_valid) & (fq <= f_hi_valid)
		if np.any(m):
			out[m] = np.exp(np.interp(np.log(fq[m]), log_f, log_asd))
		return out
	
	_eval.source = f"FILE:{path}"
	_eval.path = path
	_eval.f_min = f_lo_valid
	_eval.f_max = f_hi_valid
	_eval.sha256 = sha256_file(path)
	return _eval


def load_verified_asds():
	"""Load O4-high, A+ Design, and ET-D; abort on fallbacks or duplicate curves (atol=0)."""
	asds = {k: load_asd_file(*spec) for k, spec in ASD_SPECS.items()}
	for lbl, fn in asds.items():
		if "FALLBACK" in fn.source:
			raise RuntimeError(f"{lbl} is using a fallback curve!")
	test_f = np.array([50.0, 100.0, 200.0, 500.0])
	o4_v = asds["O4"](test_f)
	ap_v = asds["Aplus"](test_f)
	if not (np.all(np.isfinite(o4_v)) and np.all(np.isfinite(ap_v))):
		raise ValueError("Non-finite ASD values detected in [50, 500] Hz.")
	# Scale-safe relative diff (NEVER use np.allclose default atol=1e-8 on ~1e-24 strains!)
	rel_diff = float(np.max(np.abs(o4_v - ap_v) / np.maximum(np.abs(ap_v), 1e-40)))
	if rel_diff <= 1e-3:
		raise AssertionError(
			f"aligo_O4high.txt and AplusDesign.txt agree to {rel_diff:.3e} in [50, 500] Hz!"
		)
	return asds


def inv_psd_on(freqs, asd_fn):
	sn = asd_fn(freqs) ** 2
	return np.where(np.isfinite(sn) & (sn > 0.0), 1.0 / sn, 0.0)


def chirp_mass(m1, m2):
	return ((m1 * m2) ** 0.6) / np.maximum(m1 + m2, 1e-30) ** 0.2


def bns_range_mpc(asd_fn, is_et_triangle=False, f_lo=10.0):
	"""Euclidean Finn & Chernoff (1993) 1.4+1.4 Msun BNS range at rho_th = 8."""
	mc = chirp_mass(1.4, 1.4) * u.Msun
	dL_m = (1.0 * u.Mpc).to(u.m).value
	f_isco = (const.c**3 / (6.0**1.5 * np.pi * const.G * 2.8 * u.Msun)).to(u.Hz).value
	fg = np.geomspace(max(f_lo, asd_fn.f_min), min(f_isco, asd_fn.f_max), 3000)
	t_mc = (const.G * mc / const.c**3).to(u.s).value
	h_opt = (
		np.sqrt(5.0 / 24.0)
		* np.pi ** (-2.0 / 3.0)
		* (const.c.value / dL_m)
		* t_mc ** (5.0 / 6.0)
		* fg ** (-7.0 / 6.0)
	)
	r_opt = np.sqrt(4.0 * TRAPEZOID((h_opt**2) * inv_psd_on(fg, asd_fn), fg))
	geom = 1.5 if is_et_triangle else 1.0  # sqrt(9/4) for 3-arm 60-deg ET triangle
	return float(geom * r_opt / (2.264 * 8.0))


# %% Antenna Pattern Matrices (L-Shape, 3-Arm 60-deg ET-D, Finn CDF, LAL Networks)
def _l_shape_fplus_fcross(cos_theta, phi, psi):
	a = 0.5 * (1.0 + cos_theta**2)
	c2p, s2p = np.cos(2.0 * phi), np.sin(2.0 * phi)
	c2s, s2s = np.cos(2.0 * psi), np.sin(2.0 * psi)
	fp = a * c2p * c2s - cos_theta * s2p * s2s
	fc = a * c2p * s2s + cos_theta * s2p * c2s
	return fp, fc


def build_l_shape_ant(n_sky=10000, seed=42):
	rng = np.random.default_rng(seed)
	ct = rng.uniform(-1.0, 1.0, n_sky)
	phi = rng.uniform(0.0, 2.0 * np.pi, n_sky)
	psi = rng.uniform(0.0, np.pi, n_sky)
	fp, fc = _l_shape_fplus_fcross(ct, phi, psi)
	return fp * fp, fc * fc, 2.0 * fp * fc


def build_et_triangle_ant(n_sky=10000, seed=42):
	"""Exact 3-arm 60-deg Einstein Telescope antenna sum: mean(pp)=mean(xx)=0.4500."""
	rng = np.random.default_rng(seed)
	ct = rng.uniform(-1.0, 1.0, n_sky)
	phi = rng.uniform(0.0, 2.0 * np.pi, n_sky)
	psi = rng.uniform(0.0, np.pi, n_sky)
	sin60 = np.sqrt(3.0) / 2.0
	pp = np.zeros(n_sky)
	xx = np.zeros(n_sky)
	px = np.zeros(n_sky)
	for k in range(3):
		fp, fc = _l_shape_fplus_fcross(ct, phi + k * (2.0 * np.pi / 3.0), psi)
		fp *= sin60
		fc *= sin60
		pp += fp * fp
		xx += fc * fc
		px += 2.0 * fp * fc
	return pp, xx, px


def build_finn_w_sorted(n_draw=200000, seed=99):
	rng = np.random.default_rng(seed)
	ct = rng.uniform(-1.0, 1.0, n_draw)
	phi = rng.uniform(0.0, 2.0 * np.pi, n_draw)
	psi = rng.uniform(0.0, np.pi, n_draw)
	ci = rng.uniform(-1.0, 1.0, n_draw)
	fp, fc = _l_shape_fplus_fcross(ct, phi, psi)
	w = np.sqrt((fp * 0.5 * (1.0 + ci**2)) ** 2 + (fc * ci) ** 2)
	return np.sort(w)


def build_network_ant(prefixes, n_sky=6000, seed=123):
	"""Exact correlated F+, Fx response matrices via LAL detector tensors (GMST=0)."""
	rgen = np.random.default_rng(seed)
	ras = rgen.uniform(0.0, 2.0 * np.pi, n_sky)
	decs = np.arcsin(rgen.uniform(-1.0, 1.0, n_sky))
	psis = rgen.uniform(0.0, np.pi, n_sky)
	pp = np.zeros(n_sky)
	xx = np.zeros(n_sky)
	px = np.zeros(n_sky)
	for pf in prefixes:
		det = lalsim.DetectorPrefixToLALDetector(pf)
		fp = np.empty(n_sky)
		fc = np.empty(n_sky)
		for i in range(n_sky):
			fp[i], fc[i] = lal.ComputeDetAMResponse(
				det.response, float(ras[i]), float(decs[i]), float(psis[i]), 0.0
			)
		pp += fp * fp
		xx += fc * fc
		px += 2.0 * fp * fc
	return pp, xx, px


# Prebuilt isotropic banks (~5 ms vectorized)
ANT_L_SHAPE = build_l_shape_ant()
ANT_ET_TRI = build_et_triangle_ant()
W_QUAD_SORTED = build_finn_w_sorted()


# %% Waveform Wrappers, Adaptive df & Safe Survival Accumulator
def adaptive_df_det_v2(m_tot_det, q, f_lo, df_cap=0.25, t_max=128.0):
	eta = q / (1.0 + q) ** 2
	mc_det = m_tot_det * eta**0.6
	t_mc = (const.G * mc_det * u.Msun / const.c**3).to(u.s).value
	tau0 = (5.0 / 256.0) * t_mc ** (-5.0 / 3.0) * (np.pi * f_lo) ** (-8.0 / 3.0)
	t_seg = float(np.clip(1.5 * tau0, 4.0, t_max))
	df_insp = min(df_cap, 1.0 / (2.0 ** np.ceil(np.log2(t_seg))))
	f_rd_approx = 1.76e4 / m_tot_det
	df_rd = max(1.0 / 32.0, 1.0 / (2.0 ** np.ceil(np.log2(max(4.0, 80.0 / f_rd_approx)))))
	return min(df_insp, df_rd)


def fd_waveform_1gpc(m_tot_det, q, iota, phi_c, f_lo, f_max_dyn, df, approx_obj):
	m1_si = (m_tot_det / (1.0 + q)) * lal.MSUN_SI
	m2_si = (m_tot_det * q / (1.0 + q)) * lal.MSUN_SI
	hp, hc = lalsim.SimInspiralChooseFDWaveform(
		m1_si, m2_si, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
		D_L_REF_M, float(iota), float(phi_c), 0.0, 0.0, 0.0,
		df, f_lo, f_max_dyn, f_lo, None, approx_obj,
	)
	freqs = np.arange(hp.data.length) * df
	mask = (freqs >= f_lo) & (freqs <= f_max_dyn)
	return freqs[mask], hp.data.data[mask], hc.data.data[mask]


def fd_modes_custom(
	m_det, q, iota, phi_c, f_lo, f_max, df,
	modes=None, approx_name="IMRPhenomXHM", mirror_neg=True,
):
	"""FD waveform with ModeArray control (use mirror_neg=False for IMRPhenomHM!)."""
	pdict = None
	if modes is not None:
		pdict = lal.CreateDict()
		ma = lalsim.SimInspiralCreateModeArray()
		for l_m, m_m in modes:
			lalsim.SimInspiralModeArrayActivateMode(ma, int(l_m), int(m_m))
			if mirror_neg and int(m_m) != 0:
				lalsim.SimInspiralModeArrayActivateMode(ma, int(l_m), -int(m_m))
		lalsim.SimInspiralWaveformParamsInsertModeArray(pdict, ma)
	m1_si = (m_det / (1.0 + q)) * lal.MSUN_SI
	m2_si = (m_det * q / (1.0 + q)) * lal.MSUN_SI
	hp, hc = lalsim.SimInspiralChooseFDWaveform(
		m1_si, m2_si, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
		D_L_REF_M, float(iota), float(phi_c), 0.0, 0.0, 0.0,
		df, f_lo, f_max, f_lo, pdict, lalsim.GetApproximantFromString(approx_name),
	)
	freqs = np.arange(hp.data.length) * df
	mask = (freqs >= f_lo) & (freqs <= f_max)
	return freqs[mask], hp.data.data[mask], hc.data.data[mask]


def td_all_fd(m_det, q, iota, f_lo, f_max, dt, approx_name):
	"""Pure-C/TD approximant -> 5% half-Hann start taper -> rfft -> one-sided FD strain."""
	m1_si = (m_det / (1.0 + q)) * lal.MSUN_SI
	m2_si = (m_det * q / (1.0 + q)) * lal.MSUN_SI
	hp_td, _ = lalsim.SimInspiralChooseTDWaveform(
		m1_si, m2_si, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
		D_L_REF_M, float(iota), 0.0, 0.0, 0.0, 0.0,
		dt, f_lo, f_lo, None, lalsim.GetApproximantFromString(approx_name),
	)
	arr = hp_td.data.data.astype(np.float64).copy()
	nt = max(8, int(0.05 * len(arr)))
	arr[:nt] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(nt) / nt))
	n_fft = max(int(2 ** np.ceil(np.log2(len(arr)))), int(round(4.0 / dt)))
	freqs = np.fft.rfftfreq(n_fft, d=dt)
	df = 1.0 / (n_fft * dt)
	mk = (freqs >= f_lo) & (freqs <= f_max)
	return freqs[mk], (np.fft.rfft(arr, n=n_fft) * dt)[mk], df


def snr_hp(freqs, hp, df, asd_fn):
	return float(np.sqrt(4.0 * np.sum(np.abs(hp) ** 2 * inv_psd_on(freqs, asd_fn)) * df))


def mode_overlap_cos(freqs, h22, h32, df, asd_fn):
	isd = inv_psd_on(freqs, asd_fn)
	n22 = 4.0 * np.sum(np.abs(h22) ** 2 * isd) * df
	n32 = 4.0 * np.sum(np.abs(h32) ** 2 * isd) * df
	re12 = 4.0 * np.sum(np.real(h22 * np.conj(h32)) * isd) * df
	return float(re12 / np.sqrt(max(n22 * n32, 1e-60))), float(np.sqrt(n32 / max(n22, 1e-60)))


def survival_from_rho2(rho2, weight, surv_acc, r_grid=None):
	"""Accumulate weighted survival P(rho >= r_grid) without stale default-arg binding."""
	if r_grid is None:
		r_grid = R_EVAL_GRID
	rho_sorted = np.sort(np.sqrt(np.maximum(rho2, 0.0)))
	idx = np.searchsorted(rho_sorted, r_grid, side="left")
	surv_acc += weight * (1.0 - idx / len(rho_sorted))
	
	
def eval_spin_pdet(
	m_det, q, r_th, asd_fn, ant_tri, spins, approx_name,
	n_iota=11, n_phi=4, full_sphere=False, is_et=False,
):
	"""Evaluate exact orientation-averaged p_det and RMS SNR for arbitrary spins."""
	s1x, s1y, s1z, s2x, s2y, s2z = spins
	f_lo_floor = (2.0 if m_det >= 150.0 else 5.0) if is_et else 10.0
	f_lo = max(asd_fn.f_min, f_lo_floor)
	f_max = min(2048.0, max(256.0, 6.0 * (1.76e4 / m_det)))
	df = adaptive_df_det_v2(m_det, q, f_lo)
	approx = lalsim.GetApproximantFromString(approx_name)
	m1_si = (m_det / (1.0 + q)) * lal.MSUN_SI
	m2_si = (m_det * q / (1.0 + q)) * lal.MSUN_SI
	
	gl_n, gl_w = np.polynomial.legendre.leggauss(n_iota)
	cis, wis = (gl_n, 0.5 * gl_w) if full_sphere else (0.5 * (gl_n + 1.0), 0.5 * gl_w)
	phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
	pp_a, xx_a, px_a = ant_tri
	
	pdet = r2_avg = 0.0
	for ci, wi in zip(cis, wis):
		wj = wi / len(phis)
		iota = float(np.arccos(np.clip(ci, -1.0, 1.0)))
		for ph in phis:
			hp, hc = lalsim.SimInspiralChooseFDWaveform(
				m1_si, m2_si, s1x, s1y, s1z, s2x, s2y, s2z,
				D_L_REF_M, iota, float(ph), 0.0, 0.0, 0.0,
				df, f_lo, f_max, f_lo, None, approx,
			)
			freqs = np.arange(hp.data.length) * df
			mask = (freqs >= f_lo) & (freqs <= f_max)
			inv_s = inv_psd_on(freqs[mask], asd_fn)
			hpm, hcm = hp.data.data[mask], hc.data.data[mask]
			pp = 4.0 * np.sum(np.abs(hpm) ** 2 * inv_s) * df
			xx = 4.0 * np.sum(np.abs(hcm) ** 2 * inv_s) * df
			px = 4.0 * np.sum(np.real(hpm * np.conj(hcm)) * inv_s) * df
			r2 = pp_a * pp + xx_a * xx + px_a * px
			pdet += wj * float(np.mean(r2 >= r_th**2))
			r2_avg += wj * float(np.mean(r2))
	return float(pdet), float(np.sqrt(r2_avg))


# %% Cosmology Redshift Shells, JS Divergence & Cached Grid Interpolators
def trapz_weights(x):
	w = np.zeros_like(x, dtype=np.float64)
	dx = np.diff(x)
	w[0] = 0.5 * dx[0]
	w[1:-1] = 0.5 * (dx[:-1] + dx[1:])
	w[-1] = 0.5 * dx[-1]
	return w


def make_z_shell(z_max, n_z=80):
	zg = np.concatenate(([0.0], np.geomspace(0.005, z_max, n_z)))
	dL = np.zeros_like(zg)
	dL[1:] = COSMO.luminosity_distance(zg[1:]).to(u.Gpc).value
	dv = np.zeros_like(zg)
	dv[1:] = COSMO.differential_comoving_volume(zg[1:]).to(u.Gpc**3 / u.sr).value * 4.0 * np.pi
	sw = (dv / (1.0 + zg)) * trapz_weights(zg)
	return zg, dL, sw


def js_divergence_bits(p, q):
	p = np.asarray(p, dtype=np.float64)
	q = np.asarray(q, dtype=np.float64)
	if p.sum() <= 0 or q.sum() <= 0:
		return np.nan
	p = p / p.sum()
	q = q / q.sum()
	m = 0.5 * (p + q)
	
	def _kl(a, b):
		mk = (a > 0) & (b > 0)
		return float(np.sum(a[mk] * np.log2(a[mk] / b[mk])))
	
	return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def load_pdet_interpolators(grid_path=GRID_CACHE_V2):
	with np.load(grid_path, allow_pickle=False) as g:
		m_g = g["M_DET_GRID"]
		q_g = g["Q_GRID"]
		r_g = g["R_EVAL_GRID"]
		meta = {
			"o4_src": str(g["o4_src"]),
			"aplus_src": str(g["aplus_src"]),
			"etd_src": str(g["etd_src"]),
			"n_iota": int(g["n_iota"]),
			"n_phi": int(g["n_phi"]),
		}
		rms = {
			f"{d}_{w}": g[f"rms_{d}_{w}"].astype(np.float64)
			for d in ("O4", "Aplus", "ETD")
			for w in ("FC", "XAS", "XHM")
		}
		interps = {
			(d, w): RegularGridInterpolator(
				(np.log(m_g), q_g, np.log(r_g)),
				g[f"{d}_{w}"].astype(np.float64),
				method="linear",
				bounds_error=False,
				fill_value=np.nan,
			)
			for d in ("O4", "Aplus", "ETD")
			for w in ("FC", "XAS", "XHM")
		}
	bounds = (m_g, q_g, r_g)
	return bounds, interps, rms, meta


def eval_pdet_on_z(interps, bounds, dtag, wtag, m_vec, q_vec, z_vec, dL_vec, rho_th):
	m_g, q_g, r_g = bounds
	m_det = m_vec[:, None] * (1.0 + z_vec[None, :])
	q_2d = np.broadcast_to(q_vec[:, None], m_det.shape)
	r_eff = np.broadcast_to(rho_th * dL_vec[None, :], m_det.shape)
	pts = np.stack(
		[
			np.clip(np.log(m_det), np.log(m_g[0]), np.log(m_g[-1])),
			np.clip(q_2d, float(q_g[0]), float(q_g[-1])),
			np.clip(np.log(np.maximum(r_eff, 1e-12)), np.log(r_g[0]), np.log(r_g[-1])),
		],
		axis=-1,
	)
	p = interps[(dtag, wtag)](pts)
	p = np.where(r_eff <= r_g[0], 1.0, p)
	p = np.where(r_eff >= r_g[-1], 0.0, p)
	return np.clip(p, 0.0, 1.0)


def precompute_2d_pdet_cells(interps, bounds, dtag, wtag, z_vec, dL_vec, rho_th=8.0):
	return eval_pdet_on_z(interps, bounds, dtag, wtag, MT2D.ravel(), Q2D.ravel(), z_vec, dL_vec, rho_th)
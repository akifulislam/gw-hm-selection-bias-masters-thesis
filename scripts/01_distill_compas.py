#!/usr/bin/env python3

# %% Distillation Config & Source Map (zenodo.5651073)
import os
import shutil
import time
import zipfile

import h5py
import numpy as np

from hm_core import DISTILLED_DIR, MODELS, MSSFR_ORDER

RAW_COMPAS_DIR = "data/compas"
DELETE_EXTRACTED_H5 = True
COMPRESS_NPZ = True
FORCE_REDISTILL = False
CHUNK_SIZE = 500_000

MODEL_SOURCES = {
	"A": (os.path.join(RAW_COMPAS_DIR, "fiducial.zip"), "fiducial/COMPASCompactOutput_BBH_A.h5"),
	"K": (os.path.join(RAW_COMPAS_DIR, "fiducial.zip"), "fiducial/COMPASCompactOutput_BBH_K.h5"),
	"D": (os.path.join(RAW_COMPAS_DIR, "massTransferEfficiencyFixed_0_75.zip"), "massTransferEfficiencyFixed_0_75/COMPASCompactOutput_BBH_D.h5"),
	"L": (os.path.join(RAW_COMPAS_DIR, "rapid.zip"), "rapid/COMPASCompactOutput_BBH_L.h5"),
	"O": (os.path.join(RAW_COMPAS_DIR, "noPISN.zip"), "noPISN/COMPASCompactOutput_BBH_O.h5"),
	"S": (os.path.join(RAW_COMPAS_DIR, "wolf_rayet_multiplier_0_1.zip"), "wolf_rayet_multiplier_0_1/COMPASCompactOutput_BBH_S.h5"),
}

KEEP_WI_KEYS = list(MSSFR_ORDER)
KEEP_WD_KEYS = list(MSSFR_ORDER)
os.makedirs(DISTILLED_DIR, exist_ok=True)


# %% Per-Model Rate-Grid Parser & Streaming Distiller (BBH_O Safe)
def extract_rate_grid_per_model(grp):
	"""Parse per-model R_XXX(z) tables without NaN union grids across 0.0125 vs 0.012 rounding."""
	keys = sorted(grp.keys())
	r_keys = [k for k in keys if k.startswith("R_")]
	if not r_keys:
		raise KeyError(f"No R_* datasets found in HDF5 group {grp.name}; keys={keys}")
	shared_z = None
	for z_cand in ("redshifts", "redshift", "z_grid", "z"):
		if z_cand in grp:
			shared_z = np.asarray(grp[z_cand][:], dtype=np.float64).ravel()
			break
		
	z_rows, r_rows = [], []
	for rk in r_keys:
		suf = rk.split("_", 1)[1]
		rv = np.asarray(grp[rk][:], dtype=np.float64).ravel()
		zv = None
		for z_cand in (f"redshifts_{suf}", f"redshift_{suf}", f"z_{suf}"):
			if z_cand in grp:
				zv = np.asarray(grp[z_cand][:], dtype=np.float64).ravel()
				break
		if zv is None:
			if shared_z is not None and len(shared_z) == len(rv):
				zv = shared_z
			else:
				raise KeyError(
					f"Cannot resolve matching redshift axis for {grp.name}/{rk} (len={len(rv)}). "
					f"Available keys: {keys}"
				)
		z_rows.append(zv)
		r_rows.append(rv)
		
	n_max = max(len(r) for r in r_rows)
	z_mat = np.full((len(r_keys), n_max), np.nan, dtype=np.float64)
	r_mat = np.full((len(r_keys), n_max), np.nan, dtype=np.float64)
	for i, (zv, rv) in enumerate(zip(z_rows, r_rows)):
		z_mat[i, : len(zv)] = zv
		r_mat[i, : len(rv)] = rv
	return np.array(r_keys), z_mat, r_mat


def distill_compas_model(model_tag):
	t0 = time.time()
	zip_path, member = MODEL_SOURCES[model_tag]
	h5_path = os.path.join(RAW_COMPAS_DIR, member)
	out_npz = os.path.join(DISTILLED_DIR, f"COMPAS_BBH_{model_tag}_distilled.npz")
	
	if os.path.exists(out_npz) and not FORCE_REDISTILL:
		print(f"[{model_tag}] Already distilled: {out_npz} (skipping; set FORCE_REDISTILL=True to rebuild)")
		return
	
	if not os.path.exists(h5_path):
		free_gb = shutil.disk_usage(".").free / 1e9
		if free_gb < 26.0:
			raise RuntimeError(f"Only {free_gb:.1f} GB free; need >= 26 GB to unpack {member}.")
		if not os.path.exists(zip_path):
			raise FileNotFoundError(f"Missing archive {zip_path} (download from zenodo.5651073).")
		print(f"\n[{model_tag}] Extracting {member} from {os.path.basename(zip_path)}...")
		with zipfile.ZipFile(zip_path, "r") as zf:
			zf.extract(member, RAW_COMPAS_DIR)
			
	print(f"\n[{model_tag}] Streaming {h5_path} ({os.path.getsize(h5_path)/1e9:.2f} GB)...")
	with h5py.File(h5_path, "r") as f:
		dco = f["doubleCompactObjects"]
		sys_g = f["systems"]
		wi = f["weights_intrinsic"]
		wd = f["weights_detected"]
		
		n_rows = int(dco["M1"].shape[0])
		n_sys = int(sys_g["SEED"].shape[0])
		n_wi = int(wi["SEED"].shape[0])
		n_wd = int(wd["SEED"].shape[0])
		
		# Hard requirement: physics & weight tables MUST align row-for-row
		if not (n_wi == n_rows and n_wd == n_rows):
			raise RuntimeError(
				f"[{model_tag}] Weight row mismatch: dco={n_rows:,d}, wi={n_wi:,d}, wd={n_wd:,d}, systems={n_sys:,d}"
			)
		# No columns are extracted from `systems` (BBH_O has 22 duplicate seeds there)
		sys_aligned = n_sys == n_rows
		if not sys_aligned:
			print(f"  [INFO] systems rows ({n_sys:,d}) != dco/wi/wd ({n_rows:,d}); skipping systems SEED check.")
			
		all_w_keys = sorted(k for k in wi.keys() if k != "SEED")
		wi_keep = [k for k in KEEP_WI_KEYS if k in wi]
		wd_keep = [k for k in KEEP_WD_KEYS if k in wd]
		
		r_models, z_int_mat, R_int_z = extract_rate_grid_per_model(f["weights_intrinsicPerRedshift"])
		_, z_det_mat, R_det_z = extract_rate_grid_per_model(f["weights_detectedPerRedshift"])
		
		cols = [
			"m1_bh", "m2_bh", "mass_reversed", "m1_zams", "m2_zams",
			"Z1", "a_dco_AU", "e_dco", "t_form_Myr", "t_c_Myr", "w_sw",
			"ppisn1", "ppisn2", "pisn1", "pisn2", "opt_ce", "mt_case1", "mt_case2",
		]
		cols += [f"wi_{k}" for k in wi_keep]
		cols += [f"wd_{k}" for k in wd_keep]
		buf = {c: [] for c in cols}
		
		tot_Ri0 = {k: 0.0 for k in all_w_keys}
		tot_Rd = {k: 0.0 for k in all_w_keys}
		n_kept = 0
		
		for s in range(0, n_rows, CHUNK_SIZE):
			e = min(s + CHUNK_SIZE, n_rows)
			sd_dco = dco["seed"][s:e].ravel()
			sd_wi = wi["SEED"][s:e].ravel()
			sd_wd = wd["SEED"][s:e].ravel()
			if not (np.array_equal(sd_dco, sd_wi) and np.array_equal(sd_dco, sd_wd)):
				raise RuntimeError(f"[{model_tag}] dco/wi/wd SEED misalignment in chunk [{s}:{e}]!")
			if sys_aligned and not np.array_equal(sd_dco, sys_g["SEED"][s:e].ravel()):
				sys_aligned = False
				print(f"  [INFO] systems SEED differs at [{s}:{e}]; continuing with verified dco==wi==wd.")
				
			for wk in all_w_keys:
				tot_Ri0[wk] += float(np.sum(wi[wk][s:e]))
				tot_Rd[wk] += float(np.sum(wd[wk][s:e]))
				
			mh = dco["mergesInHubbleTimeFlag"][s:e].ravel().astype(bool)
			st1 = dco["stellarType1"][s:e].ravel()
			st2 = dco["stellarType2"][s:e].ravel()
			mask = mh & (st1 == 14) & (st2 == 14)
			if not np.any(mask):
				continue
			
			m1_raw = dco["M1"][s:e].ravel()[mask]
			m2_raw = dco["M2"][s:e].ravel()[mask]
			buf["m1_bh"].append(np.maximum(m1_raw, m2_raw).astype(np.float32))
			buf["m2_bh"].append(np.minimum(m1_raw, m2_raw).astype(np.float32))
			buf["mass_reversed"].append((m2_raw > m1_raw).astype(bool))
			buf["m1_zams"].append(dco["M1ZAMS"][s:e].ravel()[mask].astype(np.float32))
			buf["m2_zams"].append(dco["M2ZAMS"][s:e].ravel()[mask].astype(np.float32))
			buf["Z1"].append(dco["Metallicity1"][s:e].ravel()[mask].astype(np.float32))
			buf["a_dco_AU"].append(dco["separationDCOFormation"][s:e].ravel()[mask].astype(np.float32))
			buf["e_dco"].append(dco["eccentricityDCOFormation"][s:e].ravel()[mask].astype(np.float32))
			buf["t_form_Myr"].append(dco["tform"][s:e].ravel()[mask].astype(np.float32))
			buf["t_c_Myr"].append(dco["tc"][s:e].ravel()[mask].astype(np.float32))
			buf["w_sw"].append(dco["weight"][s:e].ravel()[mask].astype(np.float32))
			buf["ppisn1"].append(dco["PPISNPrimary"][s:e].ravel()[mask].astype(bool))
			buf["ppisn2"].append(dco["PPISNSecondary"][s:e].ravel()[mask].astype(bool))
			buf["pisn1"].append(dco["PISNPrimary"][s:e].ravel()[mask].astype(bool))
			buf["pisn2"].append(dco["PISNSecondary"][s:e].ravel()[mask].astype(bool))
			buf["opt_ce"].append(dco["optimisticCEFlag"][s:e].ravel()[mask].astype(bool))
			buf["mt_case1"].append(dco["PrimaryMTCase"][s:e].ravel()[mask].astype(np.int8))
			buf["mt_case2"].append(dco["SecondaryMTCase"][s:e].ravel()[mask].astype(np.int8))
			for wk in wi_keep:
				buf[f"wi_{wk}"].append(wi[wk][s:e].ravel()[mask].astype(np.float32))
			for wk in wd_keep:
				buf[f"wd_{wk}"].append(wd[wk][s:e].ravel()[mask].astype(np.float32))
			n_kept += int(np.sum(mask))
			
	payload = {c: np.concatenate(v) for c, v in buf.items()}
	payload.update({
		"model_tag": np.array(model_tag),
		"units_note": np.array("masses=Msun, a_dco_AU=AU, t_form_Myr=Myr, t_c_Myr=Myr, wi=Gpc^-3 yr^-1, wd=yr^-1"),
		"n_rows_raw": np.array(n_rows, dtype=np.int64),
		"n_rows_systems": np.array(n_sys, dtype=np.int64),
		"n_merging_bbh": np.array(n_kept, dtype=np.int64),
		"mssfr_all_keys": np.array(all_w_keys),
		"mssfr_wi_kept_keys": np.array(wi_keep),
		"mssfr_wd_kept_keys": np.array(wd_keep),
		"tot_R_int_z0": np.array([tot_Ri0[k] for k in all_w_keys], dtype=np.float64),
		"tot_R_det": np.array([tot_Rd[k] for k in all_w_keys], dtype=np.float64),
		"r_grid_models": r_models,
		"z_int_per_model": z_int_mat,
		"z_det_per_model": z_det_mat,
		"R_int_per_z": R_int_z,
		"R_det_per_z": R_det_z,
	})
	
	print(f"  Saving {out_npz} (compress={COMPRESS_NPZ})...")
	(np.savez_compressed if COMPRESS_NPZ else np.savez)(out_npz, **payload)
	
	with np.load(out_npz, allow_pickle=False) as chk:
		assert int(chk["n_merging_bbh"]) == len(chk["m1_bh"])
		w0 = chk["wi_w_000"].astype(np.float64)
		w0_sum = float(np.sum(w0))
		i_000 = int(np.where(chk["mssfr_all_keys"] == "w_000")[0][0])
		ref_000 = float(chk["tot_R_int_z0"][i_000])
		assert np.isclose(w0_sum, ref_000, rtol=1e-4), f"w_000 mismatch: {w0_sum:.4f} vs {ref_000:.4f}"
		sz_mb = os.path.getsize(out_npz) / 1024**2
		print(f"  VERIFIED [{model_tag}] -> {sz_mb:.1f} MB in {time.time()-t0:.1f}s | {n_kept:,d}/{n_rows:,d} BBHs | R0={w0_sum:.2f}")
		
	if DELETE_EXTRACTED_H5 and os.path.exists(out_npz):
		os.remove(h5_path)
		print(f"  Deleted temp .h5: {h5_path}")
		
		
# %% Run 6-Model Distillation, Clean Folders & Print Summary Table
def main():
	for tag in MODELS:
		distill_compas_model(tag)
		
	for sub in ("fiducial", "massTransferEfficiencyFixed_0_75", "rapid", "noPISN", "wolf_rayet_multiplier_0_1"):
		dpath = os.path.join(RAW_COMPAS_DIR, sub)
		if os.path.isdir(dpath) and not os.listdir(dpath):
			os.rmdir(dpath)
			
	print("\n=== Distilled 6-Model COMPAS Summary (w_000 baseline) ===")
	print(f"{'Mod':>3s} | {'NPZ MB':>7s} | {'BBHs':>10s} | {'R0(w_000)':>9s} | {'Max Mtot':>8s} | {'Mt>=80 wt%':>10s} | {'q<=0.5 wt%':>10s} | {'q<=0.3 wt%':>10s}")
	print("-" * 86)
	for tag in MODELS:
		fp = os.path.join(DISTILLED_DIR, f"COMPAS_BBH_{tag}_distilled.npz")
		if not os.path.exists(fp):
			continue
		sz = os.path.getsize(fp) / 1024**2
		with np.load(fp, allow_pickle=False) as d:
			m1, m2 = d["m1_bh"], d["m2_bh"]
			mtot = m1 + m2
			q = m2 / np.maximum(m1, 1e-12)
			w0 = d["wi_w_000"].astype(np.float64)
			ws = max(float(np.sum(w0)), 1e-30)
			print(
				f"{tag:>3s} | {sz:7.1f} | {int(d['n_merging_bbh']):10,d} | {ws:9.2f} | "
				f"{mtot.max():8.1f} | {100.0*np.sum(w0[mtot>=80])/ws:9.2f}% | "
				f"{100.0*np.sum(w0[q<=0.5])/ws:9.1f}% | {100.0*np.sum(w0[q<=0.3])/ws:9.1f}%"
			)
			
			
if __name__ == "__main__":
	main()
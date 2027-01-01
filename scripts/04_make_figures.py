#!/usr/bin/env python3

# %% Imports & Shared Figure Saver (PDF + 300-DPI PNG)
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np

from hm_core import (
	ART_DIR,
	DISTILLED_DIR,
	FIG_DIR,
	GRID_CACHE_V2,
	GWTC3_DIR,
	MODELS,
	MODEL_COLORS,
	MODEL_LABELS,
	MSSFR_CACHE_V2,
	MT2D,
	MT_H_C,
	MT_H_EDGES,
	Q2D,
	Q_H_EDGES,
	Z_VT_MAX,
	eval_pdet_on_z,
	load_pdet_interpolators,
	make_z_shell,
)

SHOW_PLOTS = False  # Notebook overrides to True when displaying inline
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)


def _save_pair(fig, stem):
	pdf_p = os.path.join(FIG_DIR, f"{stem}.pdf")
	png_p = os.path.join(FIG_DIR, f"{stem}.png")
	fig.savefig(pdf_p, format="pdf", facecolor="white", edgecolor="none", bbox_inches="tight", pad_inches=0.12)
	fig.savefig(png_p, format="png", dpi=300, facecolor="white", edgecolor="none", bbox_inches="tight", pad_inches=0.12)
	print(f"Saved: {pdf_p} & {png_p}")
	if SHOW_PLOTS:
		plt.show()
	else:
		plt.close(fig)
		
		
# %% [Cell F2] Figure 1 — 6-Model Intrinsic COMPAS Overview
def make_fig_intrinsic_overview():
	mt_edges = np.linspace(5.0, 180.0, 71)
	q_edges = np.linspace(0.0, 1.0, 41)
	mt_c = 0.5 * (mt_edges[:-1] + mt_edges[1:])
	q_c = 0.5 * (q_edges[:-1] + q_edges[1:])
	fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=160)
	
	for tag in MODELS:
		with np.load(os.path.join(DISTILLED_DIR, f"COMPAS_BBH_{tag}_distilled.npz"), allow_pickle=False) as d:
			m1, m2 = d["m1_bh"].astype(np.float64), d["m2_bh"].astype(np.float64)
			mt, q = m1 + m2, m2 / np.maximum(m1, 1e-12)
			w0 = d["wi_w_000"].astype(np.float64)
			h_mt, _ = np.histogram(mt, bins=mt_edges, weights=w0, density=True)
			h_q, _ = np.histogram(q, bins=q_edges, weights=w0, density=True)
			ir0 = [str(x) for x in d["r_grid_models"]].index("R_000")
			z_r, R_r = d["z_int_per_model"][ir0], d["R_int_per_z"][ir0]
			ok_r = np.isfinite(z_r) & np.isfinite(R_r)
		col, lbl = MODEL_COLORS[tag], MODEL_LABELS[tag]
		axes[0].step(mt_c, h_mt, where="mid", color=col, lw=1.9, label=lbl)
		axes[1].step(q_c, h_q, where="mid", color=col, lw=1.9, label=lbl)
		axes[2].plot(z_r[ok_r], R_r[ok_r], color=col, lw=2.0, label=lbl)
		
	axes[0].axvline(80.0, color="#64748b", ls=":", lw=1.2)
	axes[0].set_yscale("log"); axes[0].set_ylim(1e-6, 0.25); axes[0].set_xlim(5.0, 175.0)
	axes[0].set_xlabel(r"Source-Frame Total Mass $M_{\mathrm{tot}}\ [M_\odot]$", fontsize=11)
	axes[0].set_ylabel(r"$\mathrm{d}P / \mathrm{d}M_{\mathrm{tot}}\ [M_\odot^{-1}]$", fontsize=11)
	axes[0].set_title(r"Local Intrinsic $M_{\mathrm{tot}}$ (`w_000`)", fontsize=12)
	axes[0].grid(True, which="both", alpha=0.45)
	axes[0].legend(frameon=True, facecolor="white", edgecolor="#94a3b8", fontsize=8.3)
	
	axes[1].axvline(0.3, color="#64748b", ls=":", lw=1.2); axes[1].set_xlim(0.0, 1.0)
	axes[1].set_xlabel(r"Mass Ratio $q = m_2 / m_1$", fontsize=11)
	axes[1].set_ylabel(r"$\mathrm{d}P / \mathrm{d}q$", fontsize=11)
	axes[1].set_title(r"Local Intrinsic Mass Ratio (`w_000`)", fontsize=12)
	axes[1].grid(True, alpha=0.45)
	
	axes[2].axhspan(17.9, 44.0, xmin=0.0, xmax=0.08, color="#15803d", alpha=0.30, label=r"GWTC-3 $\mathcal{R}_0$")
	axes[2].set_yscale("log"); axes[2].set_xlim(0.0, 2.5)
	axes[2].set_xlabel(r"Merger Redshift $z_m$", fontsize=11)
	axes[2].set_ylabel(r"$\mathcal{R}_{\mathrm{BBH}}(z_m)\ [\mathrm{Gpc}^{-3}\,\mathrm{yr}^{-1}]$", fontsize=11)
	axes[2].set_title(r"Bundled COMPAS $\mathcal{R}(z)$ (`R_000`)", fontsize=12)
	axes[2].grid(True, which="both", alpha=0.45)
	axes[2].legend(frameon=True, facecolor="white", edgecolor="#94a3b8", fontsize=8.3)
	
	fig.tight_layout()
	_save_pair(fig, "compas_6model_intrinsic_overview")
	
	
# %% Figure 2 — Global vs High-Mass Tail HM Selection Bias (rho_th=8)
def make_fig_selection_bias_v2():
	bounds, interps, _, _ = load_pdet_interpolators(GRID_CACHE_V2)
	z_vt = {d: make_z_shell(zm, n_z=70 if zm < 5 else 90) for d, zm in Z_VT_MAX.items()}
	res = {}
	for tag in MODELS:
		with np.load(os.path.join(DISTILLED_DIR, f"COMPAS_BBH_{tag}_distilled.npz"), allow_pickle=False) as d:
			m1, m2 = d["m1_bh"].astype(np.float64), d["m2_bh"].astype(np.float64)
			w0 = d["wi_w_000"].astype(np.float64)
			H, _, _ = np.histogram2d(m1 + m2, m2 / np.maximum(m1, 1e-12), bins=(MT_H_EDGES, Q_H_EDGES), weights=w0)
		nz_i, nz_j = np.nonzero(H > 0.0)
		m_nz, q_nz = MT2D[nz_i, nz_j], Q2D[nz_i, nz_j]
		p0_nz = H[nz_i, nz_j] / np.sum(H)
		m60 = m_nz >= 60.0
		for dtag in ("O4", "Aplus", "ETD"):
			zv, dlv, swv = z_vt[dtag]
			vt, p_mt = {}, {}
			for wt in ("XAS", "XHM"):
				pv = eval_pdet_on_z(interps, bounds, dtag, wt, m_nz, q_nz, zv, dlv, 8.0)
				vc = p0_nz * np.sum(pv * swv[None, :], axis=1)
				vt[wt] = (float(vc.sum()), float(vc[m60].sum()))
				p_mt[wt] = np.bincount(nz_i, weights=vc, minlength=len(MT_H_C))
			res[(dtag, tag)] = {
				"b_XAS": 100.0 * (vt["XHM"][0] / max(vt["XAS"][0], 1e-30) - 1.0),
				"b_m60": 100.0 * (vt["XHM"][1] / max(vt["XAS"][1], 1e-30) - 1.0),
				"p_mt": p_mt,
			}
			
	fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=160)
	x, bw = np.arange(len(MODELS)), 0.26
	d_col = {"O4": "#0072B2", "Aplus": "#009E73", "ETD": "#D55E00"}
	d_lbl = {"O4": r"O4-high ($z \leq 2.49$)", "Aplus": r"A+ ($z \leq 4.0$)", "ETD": r"ET-D ($z \leq 12.0$)"}
	
	for k, dt in enumerate(("O4", "Aplus", "ETD")):
		axes[0].bar(x + (k - 1) * bw, [res[(dt, m)]["b_XAS"] for m in MODELS], width=bw, color=d_col[dt], label=d_lbl[dt])
		axes[1].bar(x + (k - 1) * bw, [res[(dt, m)]["b_m60"] for m in MODELS], width=bw, color=d_col[dt], label=d_lbl[dt])
		ph, pa = res[(dt, "O")]["p_mt"]["XHM"], res[(dt, "O")]["p_mt"]["XAS"]
		ok = pa > (1e-4 * np.max(pa))
		axes[2].plot(MT_H_C, np.where(ok, ph / np.maximum(pa, 1e-30), np.nan), lw=2.1, color=d_col[dt], label=d_lbl[dt])
		
	axes[0].axhline(0.0, color="#334155", lw=1.0); axes[0].set_xticks(x); axes[0].set_xticklabels(MODELS)
	axes[0].set_ylabel(r"$\langle VT \rangle_{\mathrm{XHM}} / \langle VT \rangle_{\mathrm{XAS}} - 1\ [\%]$", fontsize=11)
	axes[0].set_title(r"Global HM Rate Bias ($\rho_{\mathrm{th}} = 8$)", fontsize=12)
	axes[0].grid(True, axis="y", alpha=0.45); axes[0].legend(frameon=True, facecolor="white", edgecolor="#94a3b8", fontsize=8.5)
	
	axes[1].axhline(0.0, color="#334155", lw=1.0); axes[1].set_xticks(x); axes[1].set_xticklabels(MODELS)
	axes[1].set_ylabel(r"Tail Bias ($M_{\mathrm{tot}} \geq 60\,M_\odot$)\ $[\%]$", fontsize=11)
	axes[1].set_title(r"High-Mass Tail HM Bias ($\rho_{\mathrm{th}} = 8$)", fontsize=12)
	axes[1].grid(True, axis="y", alpha=0.45)
	
	axes[2].axhline(1.0, color="#334155", ls="--", lw=1.0); axes[2].set_xlim(15.0, 175.0)
	axes[2].set_xlabel(r"Source-Frame Total Mass $M_{\mathrm{tot}}\ [M_\odot]$", fontsize=11)
	axes[2].set_ylabel(r"$\langle VT \rangle_{\mathrm{XHM}}(M) / \langle VT \rangle_{\mathrm{XAS}}(M)$", fontsize=10.5)
	axes[2].set_title(r"Model O (no PISN): HM Gain vs. $M_{\mathrm{tot}}$", fontsize=12)
	axes[2].grid(True, alpha=0.45); axes[2].legend(frameon=True, facecolor="white", edgecolor="#94a3b8", fontsize=8.5)
	
	fig.tight_layout()
	_save_pair(fig, "compas_6model_hm_selection_bias_v2")
	
	
# %% Figures 3 & 4 — (3,+-2) Heatmap, MSSFR Bracket & Booktabs LaTeX Table
def make_fig_32_heatmaps():
	with np.load(GRID_CACHE_V2, allow_pickle=False) as g:
		m_g, q_g = g["M_DET_GRID"], g["Q_GRID"]
		fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.6), dpi=160, sharex=True, sharey=True)
		det_meta = [("O4", "O4-high"), ("Aplus", "A+ (O5)"), ("ETD", "ET-D (3-arm)")]
		targets = [(0.15, r"Face-on limited ($p_{\mathrm{XAS}} = 0.15$)"), (0.75, r"Edge-on limited ($p_{\mathrm{XAS}} = 0.75$)")]
		im_last = None
		for row, (ptarg, rlbl) in enumerate(targets):
			for col, (dt, dtitle) in enumerate(det_meta):
				pa_c, ph_c = g[f"{dt}_XAS"], g[f"{dt}_XHM"]
				dp_map = np.full((len(q_g), len(m_g)), np.nan)
				for im_i in range(len(m_g)):
					for iq_i in range(len(q_g)):
						pa_a = pa_c[im_i, iq_i, ::-1]
						dp_a = ph_c[im_i, iq_i, ::-1] - pa_a
						if pa_a[0] <= ptarg <= pa_a[-1] and (pa_a[-1] - pa_a[0]) > 0.2:
							dp_map[iq_i, im_i] = float(np.interp(ptarg, pa_a, dp_a))
				ax = axes[row, col]
				im_last = ax.pcolormesh(m_g, q_g, dp_map, shading="auto", cmap="RdBu_r", vmin=-0.05, vmax=0.05)
				ax.contour(m_g, q_g, np.nan_to_num(dp_map, nan=0.0), levels=[0.0], colors="#111827", linewidths=1.1, linestyles="--")
				ax.set_xscale("log")
				if row == 0:
					ax.set_title(dtitle, fontsize=12.5)
				if col == 0:
					ax.set_ylabel(f"{rlbl}\nMass Ratio $q = m_2 / m_1$", fontsize=10.5)
				if row == 1:
					ax.set_xlabel(r"Detector-Frame Total Mass $M_{\mathrm{tot,det}}\ [M_\odot]$", fontsize=11)
				ax.grid(True, which="both", alpha=0.25)
				
	cbar = fig.colorbar(im_last, ax=axes, fraction=0.022, pad=0.02)
	cbar.set_label(r"$p_{\mathrm{det}}(\mathrm{IMRPhenomXHM}) - p_{\mathrm{det}}(\mathrm{IMRPhenomXAS})$", fontsize=11.5)
	fig.suptitle(r"Higher-Mode Selection Shift: $(3,\pm 2)$ Destructive Dip vs. Odd-$m$ Boost", fontsize=13.5, y=0.99)
	fig.subplots_adjust(right=0.91, hspace=0.14, wspace=0.08)
	_save_pair(fig, "hm_32_sign_flip_heatmaps")
	
	
def make_fig_mssfr_and_latex():
	if not os.path.exists(MSSFR_CACHE_V2):
		print(f"[SKIP] {MSSFR_CACHE_V2} not found; run 03_run_bias_and_checks.py first.")
		return
	with np.load(MSSFR_CACHE_V2, allow_pickle=False) as b:
		mods = [str(m) for m in b["models"]]
		R0, b_xas, b_q03, b_fc, b_m60 = b["R0"], b["b_XAS"], b["b_q03"], b["b_FC"], b["b_m60"]
		
	fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=160)
	x = np.arange(len(mods))
	for i in range(len(mods)):
		axes[0].plot([x[i], x[i]], [np.nanmin(R0[i]), np.nanmax(R0[i])], color="#64748b", lw=4.0, solid_capstyle="round")
	axes[0].scatter(x, R0[:, 0], color="#111827", zorder=5, s=48, label=r"Baseline `w_000`")
	axes[0].axhspan(17.9, 44.0, color="#15803d", alpha=0.22, label=r"GWTC-3 $\mathcal{R}_0$ 90% CI")
	axes[0].set_yscale("log"); axes[0].set_xticks(x); axes[0].set_xticklabels(mods)
	axes[0].set_ylabel(r"Local BBH Rate $\mathcal{R}_0\ [\mathrm{Gpc}^{-3}\,\mathrm{yr}^{-1}]$", fontsize=11)
	axes[0].set_title("Astrophysical MSSFR Spread (7 Models)", fontsize=12)
	axes[0].grid(True, which="both", alpha=0.45); axes[0].legend(frameon=True, facecolor="white", edgecolor="#94a3b8", fontsize=9)
	
	d_cols = {"O4": "#0072B2", "Aplus": "#009E73", "ETD": "#D55E00"}
	d_lbls = {"O4": "O4-high", "Aplus": "A+ (O5)", "ETD": "ET-D (z<=12)"}
	for idet, dt in enumerate(("O4", "Aplus", "ETD")):
		offs = (idet - 1) * 0.24
		ym = b_xas[idet, :, 0]
		axes[1].errorbar(x + offs, ym, yerr=[ym - np.nanmin(b_xas[idet], axis=1), np.nanmax(b_xas[idet], axis=1) - ym],
						fmt="o", color=d_cols[dt], capsize=3.5, lw=2.0, label=f"{d_lbls[dt]} (global)")
		axes[1].scatter(x + offs, b_q03[idet, :, 0], facecolors="none", edgecolors=d_cols[dt], s=55, linewidths=1.5,
						label=f"{d_lbls[dt]} ($q\\leq 0.3$)")
	axes[1].axhline(0.0, color="#334155", ls="--", lw=1.0); axes[1].set_xticks(x); axes[1].set_xticklabels(mods)
	axes[1].set_ylabel(r"$\langle VT \rangle_{\mathrm{XHM}} / \langle VT \rangle_{\mathrm{XAS}} - 1\ [\%]$", fontsize=11)
	axes[1].set_title(r"HM Bias Stability Across 7 MSSFRs ($\rho_{\mathrm{th}} = 8$)", fontsize=12)
	axes[1].grid(True, alpha=0.45); axes[1].legend(frameon=True, facecolor="white", edgecolor="#94a3b8", fontsize=8.0, ncol=2)
	fig.tight_layout()
	_save_pair(fig, "mssfr_vs_waveform_bias_bracket")
	
	tex_path = os.path.join(ART_DIR, "table_6model_hm_bias.tex")
	lines = [
		r"\begin{table*}[t]", r"\centering",
		r"\caption{Higher-mode selection bias across six Broekgaarden et al.\ (2022) COMPAS BBH models ($\rho_{\mathrm{th}}=8$; $z \leq 2.49$ for O4, $z \leq 4.0$ for A+, $z \leq 12.0$ for ET-D; baseline \texttt{w\_000} with 7-MSSFR min--max bracket).}",
		r"\label{tab:hm_6model_bias}",
		r"\begin{tabular}{llrrrrr}", r"\toprule",
		r"Model & Detector & $\mathcal{R}_0$ range [$\mathrm{Gpc}^{-3}\,\mathrm{yr}^{-1}$] & $\delta\mathcal{R}/\mathcal{R}_{\mathrm{FC}}$ [\%] & $\delta\mathcal{R}/\mathcal{R}_{\mathrm{XAS}}$ [\%] & $M_{\mathrm{tot}}\geq 60\,M_\odot$ [\%] & $q\leq 0.3$ [\%] \\",
		r"\midrule",
	]
	for i, mtag in enumerate(mods):
		rmin, rmax = float(np.nanmin(R0[i])), float(np.nanmax(R0[i]))
		for idet, dname in enumerate(("O4-high", "A+ (O5)", "ET-D")):
			bx_lo, bx_hi = float(np.nanmin(b_xas[idet, i])), float(np.nanmax(b_xas[idet, i]))
			r_col = f"{rmin:.1f}--{rmax:.1f}" if idet == 0 else ""
			m_col = mtag if idet == 0 else ""
			lines.append(
				f"{m_col} & {dname} & {r_col} & ${float(b_fc[idet,i,0]):+.2f}$ & "
				f"${float(b_xas[idet,i,0]):+.2f}$ (${bx_lo:+.2f}$ to ${bx_hi:+.2f}$) & "
				f"${float(b_m60[idet,i,0]):+.2f}$ & ${float(b_q03[idet,i,0]):+.2f}$ \\\\"
			)
		if i < len(mods) - 1:
			lines.append(r"\addlinespace")
	lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
	with open(tex_path, "w") as fh:
		fh.write("\n".join(lines) + "\n")
	print(f"Saved: {tex_path}")
	
	
# %% Figure 5 — GWTC-3 O3 Mechanism B (bbhpop + imbhpop Stratified by M_det)
def make_fig_gwtc3_mechanism_b():
	imbh_p = os.path.join(GWTC3_DIR, "o1+o2+o3_imbhpop_real+semianalytic-LIGO-T2100377-v2.hdf5")
	if not os.path.exists(imbh_p):
		print(f"[SKIP] {imbh_p} not found; skipping gwtc3_mechanismB_benchmark figure.")
		return
	
	with h5py.File(imbh_p, "r") as f:
		inj = f["injections"]
		o3 = np.array(["o3" in n.lower() for n in inj["name"][:].astype(str)])
		m1, m2, z = inj["mass1_source"][o3], inj["mass2_source"][o3], inj["redshift"][o3]
		mt_d = (m1 + m2) * (1.0 + z)
		q = np.minimum(m1, m2) / np.maximum(m1, m2)
		s1z, s2z = inj["spin1z"][o3], inj["spin2z"][o3]
		chi = (np.maximum(m1, m2) * s1z + np.minimum(m1, m2) * s2z) / np.maximum(m1 + m2, 1e-12)
		rho = inj["optimal_snr_net"][o3]
		fpb = np.nan_to_num(inj["ifar_pycbc_bbh"][o3], nan=0.0, posinf=1e30, neginf=0.0) > 1.0
		
	q_edges = np.array([0.05, 0.30, 0.55, 0.80, 1.01])
	q_c = 0.5 * (q_edges[:-1] + q_edges[1:])
	fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=160)
	for lo_m, hi_m, col, mrk in [(100.0, 200.0, "#009E73", "s"), (200.0, 300.0, "#0072B2", "o"), (300.0, 400.0, "#D55E00", "^")]:
		ys, es, xs = [], [], []
		for qc, lq, hq in zip(q_c, q_edges[:-1], q_edges[1:]):
			mk = (np.abs(chi) <= 0.3) & (rho >= 12.0) & (rho < 20.0) & (mt_d >= lo_m) & (mt_d < hi_m) & (q >= lq) & (q < hq)
			n = int(mk.sum())
			if n < 20:
				continue
			p = float(np.mean(fpb[mk]))
			xs.append(qc); ys.append(p); es.append(np.sqrt(max(p * (1.0 - p), 1e-6) / n))
		ax.errorbar(xs, ys, yerr=es, fmt=f"{mrk}-", color=col, lw=2.0, capsize=3.5,
					label=rf"$M_{{\mathrm{{tot,det}}}} \in [{lo_m:.0f}, {hi_m:.0f})\,M_\odot$")
		
	ax.set_xlabel(r"Mass Ratio $q = m_2 / m_1$", fontsize=11)
	ax.set_ylabel(r"O3 `pycbc_bbh` Recovery (IFAR $> 1\,\mathrm{yr}$)", fontsize=11)
	ax.set_title(r"GWTC-3 `imbhpop` Mechanism B ($|\chi_{\mathrm{eff}}| \leq 0.3,\ 12 \leq \rho_{\mathrm{opt}} < 20$)", fontsize=11.5)
	ax.set_ylim(0.0, 0.70); ax.grid(True, alpha=0.45)
	ax.legend(frameon=True, facecolor="white", edgecolor="#94a3b8", fontsize=9)
	fig.tight_layout()
	_save_pair(fig, "gwtc3_mechanismB_benchmark")
	
	
def main():
	make_fig_intrinsic_overview()
	make_fig_selection_bias_v2()
	make_fig_32_heatmaps()
	make_fig_mssfr_and_latex()
	make_fig_gwtc3_mechanism_b()
	
	
if __name__ == "__main__":
	main()
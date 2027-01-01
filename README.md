# Higher-Mode Gravitational-Wave Selection Biases Across Six COMPAS BBH Models

Quantifying **Mechanism A** (higher-mode SNR volume gain/loss) and **Mechanism B** (real O3 matched-filter search recovery loss) for binary black hole (BBH) mergers in **O4-high**, **A+ (O5)**, and **Einstein Telescope (ET-D)**, strictly restricted to literature, waveforms, and public datasets released **on or before July 2022**.

> **Preview:** Add rendered PNG previews in `figures/` after upload:
> `![Higher-mode selection shift heatmaps](figures/hm_32_sign_flip_heatmaps.png)`
> `![MSSFR spread vs waveform bias](figures/mssfr_vs_waveform_bias_bracket.png)`

## Key Findings (`v1.0.0`)

Across **48,120,377** distilled merging BBHs from Broekgaarden et al. (2022; `zenodo.5651073`, compressed to `2,939.4 MB`), **O4-high**, **A+**, and **ET-D** ($\rho_{\mathrm{th}} = 8$, baseline `w_000`, `z <= 2.49 / 4.0 / 12.0`):

1. **Inspiral-only `FINDCHIRP` dwarfs global HM bias:** Dropping merger–ringdown (`FC` vs. `IMRPhenomXHM`) shifts $\langle VT \rangle$ by **`+36.99%` to `+66.32%`** (`O4`), **`+45.69%` to `+76.36%`** (`A+`), and **`+35.96%` to `+50.46%`** (`ET-D`)—and `+18.7%` to `+134.2%` across the 7-MSSFR bracket—vs. **`+1.23%` to `+2.08%`** (`O4`/`A+`) for `IMRPhenomXAS` vs. `IMRPhenomXHM`.
2. **Tail bias far exceeds bulk distribution shifts:** Global shape shifts are tiny ($D_{\mathrm{JS}} \sim 1.5\times 10^{-7}$–$3.5\times 10^{-5}$ bits; $W_1(M_{\mathrm{tot}}) \le 0.23\,M_\odot$ at $\rho_{\mathrm{th}}=8$), whereas the asymmetric tail ($q \le 0.30$) shifts by **`+4.97%` to `+6.15%`** (`O4`), **`+4.93%` to `+6.15%`** (`A+`), and **`+3.51%` to `+4.02%`** (`ET-D`).
3. **Waveform bias is stable across an `8.7×–18.7×` astrophysical MSSFR spread:** Across 7 MSSFR prescriptions (`w_000`, `w_313`, `w_312`, `w_112`, `w_113`, `w_122`, `w_231`), `b_XAS` moves by only `0.04–0.37` percentage points per model–detector pair.
4. **Modeled `(3, ±2)` interference flips `ET-D` volume bias negative in `IMRPhenomXHM`:** Although $\rho_{\mathrm{rms}}(\mathrm{XHM})/\rho_{\mathrm{rms}}(\mathrm{XAS}) \ge 1.0001$ everywhere, `IMRPhenomXHM` gives **`-0.30%` (`A`, `O`) to `-0.89%` (`D`, `L`)** in `ET-D`. At $M_{\mathrm{det}} = 386.8\,M_\odot, q = 1.0$, $(3,\pm 2)$ reverses $\cos(h_{22}, h_{32})$ from `+0.8419` (face-on) to `-0.8419` (edge-on), cutting edge-on $h_+$ SNR by `13.1%`. On all non-`(3,2)` modes at $M_{\mathrm{det}}=200\,M_\odot, q=1.0$, `XHM`, `SEOBNRv4HM`, and `IMRPhenomTHM` agree within `<1%`; however, uncalibrated `IMRPhenomHM` flips the `(3,2)` sign (`cos = -0.2615` face / `+0.2615` edge), so independent NR confirmation is planned for `v1.1`.
5. **Empirical Mechanism B dominates at high mass in real O3 searches (`zenodo.5636816`):** In `imbhpop` (`pycbc_bbh`, $\vert{}\chi_{\mathrm{eff}}\vert{} \le 0.3$, $12 \le \rho_{\mathrm{opt}} < 20$), recovery drops from **`0.467` to `0.240`** (`-48.6%`, `~9.4σ`) across $q$ in $M_{\mathrm{det}} \in [200, 300)\,M_\odot$, and from **`0.281` to `0.068`** (`-75.8%`, `~13.5σ`) in $[300, 400)\,M_\odot$ with flat $\langle M_{\mathrm{det}}\rangle = 346.6\text{–}347.9\,M_\odot$. Because low-$q$ inspirals are *longer* at fixed $M_{\mathrm{det}}$, duration clipping does not explain this drop; it points to `(2,2)`-template mismatch against higher modes, signal-consistency vetoes, and/or bank boundaries.

### Summary Table ($\rho_{\mathrm{th}} = 8$, `w_000` Baseline + 7-MSSFR Range)

| Model | $\mathcal{R}_0$ [`w_000`] (7-MSSFR range) | `O4` $\delta\mathcal{R}/\mathcal{R}_{\mathrm{XAS}}$ | `A+` $\delta\mathcal{R}/\mathcal{R}_{\mathrm{XAS}}$ | `ET-D` ($z\le 12$) $\delta\mathcal{R}/\mathcal{R}_{\mathrm{XAS}}$ | `O4` / Bundled $\mathcal{R}_{\mathrm{det}}$ |
|---|---|---:|---:|---:|---:|
| **A** (Fiducial) | `33.52` (`30.3–551.3`) | `+1.82%` (`+1.79`..`+1.89`) | `+1.44%` (`+1.35`..`+1.57`) | `-0.30%` (`-0.33`..`-0.01`) | `1.024×` |
| **K** (Optimistic CE) | `72.65` (`60.1–805.4`) | `+1.63%` (`+1.49`..`+1.86`) | `+1.32%` (`+1.32`..`+1.40`) | `-0.53%` (`-0.53`..`-0.35`) | `1.124×` |
| **D** ($\beta = 0.75$) | `46.79` (`37.9–600.2`) | `+1.51%` (`+1.40`..`+1.62`) | `+1.23%` (`+1.11`..`+1.24`) | `-0.89%` (`-0.89`..`-0.84`) | `0.919×` |
| **L** (Rapid SN) | `36.47` (`32.3–516.6`) | `+1.69%` (`+1.55`..`+1.84`) | `+1.29%` (`+1.29`..`+1.33`) | `-0.89%` (`-0.90`..`-0.70`) | `0.952×` |
| **O** (no PISN) | `33.74` (`30.4–567.6`) | `+1.88%` (`+1.80`..`+2.01`) | `+1.47%` (`+1.31`..`+1.58`) | `-0.30%` (`-0.30`..`0.00`) | `1.024×` |
| **S** ($f_{\mathrm{WR}} = 0.1$) | `95.36` (`76.5–664.6`) | `+2.08%` (`+2.06`..`+2.12`) | `+1.74%` (`+1.56`..`+1.83`) | `-0.43%` (`-0.45`..`-0.25`) | `1.012×` |

## Reproducing This Study (3 Tiers)

### Tier A — Zero-Download Audit (~2 min)
Inspect `figures/`, `artifacts/table_6model_hm_bias.tex`, `artifacts/checksums_sha256.txt`, and `PROVENANCE.md` directly in the browser.

### Tier B — Fast Reproduction From Cached `.npz` Files (~5–10 min, ~2.9 GiB)
1. Clone and build the Conda environment:
   ```bash
   git clone [https://github.com/akifulislam/gw-hm-selection-bias-2022.git](https://github.com/akifulislam/gw-hm-selection-bias-2022.git)
   cd gw-hm-selection-bias-2022
   conda env create -f environment.yml        # cross-platform
   # or exact Apple Silicon (osx-arm64) lock:
   # conda create -n multiband_2022 --file envs/lock-osx-arm64.txt
   conda activate multiband_2022
   ```
2. Download the companion caches (`COMPAS_BBH_*_distilled.npz`, `pdet_grids_2022_v2.npz`, `mssfr_bracket_v2.npz`) from the Zenodo companion dataset DOI (or `v1.0.0` Release assets) into `cache/compas_distilled/` and `cache/`.
3. Verify checksums (`shasum -a 256 -c artifacts/checksums_sha256.txt` on macOS, or `sha256sum -c` on Linux for the downloaded cache lines).
4. Open the notebook in JupyterLab with `FORCE_REBUILD_V2 = False` and run Cells **4C**, **5B**, and **5G** to regenerate all tables and white-background PDFs.

### Tier C — Full From-Scratch Rebuild (~3–6+ h, ~80 GB peak free disk)
1. Download `aligo_O4high.txt`, `AplusDesign.txt` (`LIGO-T2000012-v2`), and `ET-0000A-18.txt` into `data/asds/`.
2. Download the 5 COMPAS archives (`zenodo.5651073`, ~54.2 GB) into `data/compas/` and GWTC-3 v1 files (`zenodo.5636816`, Nov 8, 2021) into `data/gwtc3/`.
3. Run the streaming distiller (`DELETE_EXTRACTED_H5 = True`, one `.h5` extracted at a time) to populate `cache/compas_distilled/`.
4. Set `FORCE_REBUILD_V2 = True` in Step 3 to rebuild `cache/pdet_grids_2022_v2.npz`, then run Cells **4C**, **5A–5G**, and **6B–6C**.

### Expected Verification Benchmarks
- `ANT_ET_TRI / ANT_L_SHAPE` `<pp>` ratio `~2.25` (reference run: `2.2755`); `min(rms_XHM / rms_XAS) >= 1.000`.
- Quadrature convergence (`(11,6)` vs. `(15,10)`): `|diff| <= 0.0003` across all 4 audit points.
- Model `A` `O4`: $\langle VT \rangle_{\mathrm{XHM}} \approx 5.55\,\mathrm{Gpc}^3\,\mathrm{yr}$, $\mathcal{R}_{\mathrm{det}} \approx 285.5\,\mathrm{yr}^{-1}$ (`1.024×` COMPAS bundled `278.88`).

## Scope & Roadmap (`v1.1`)
- **Not included in `v1.0.0`:** Tier 1 `riroriro` PN+IRS wrapper (deferred until exact return-value normalization is audited) and direct numerical-relativity `(3, ±2)` phase/amplitude verification against an equal-mass `SXS` simulation (to break the `IMRPhenomXHM` vs. `IMRPhenomHM` tie).
- **License:** Code licensed under MIT; upstream datasets retain their respective Zenodo/LIGO licenses.

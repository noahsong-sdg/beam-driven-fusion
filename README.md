# Beam-Driven D–T Fusion Multiphysics Suite

Reproducible 3D multiphysics simulation suite for **beam-driven D–T fusion** spanning cold solid/gas/liquid accelerator neutron sources through beam-driven magnetic-mirror and two-component-torus plasmas. Built across **three native `linux/arm64` OrbStack containers** orchestrated from a single Python CLI:

- **`neutronics`** (`OpenMC 0.16` DAGMC/Embree + `CadQuery` + `cad-to-dagmc` + `Gmsh`, mounting JENDL-5 / ENDF/B-VIII.0 / FENDL-3.2 libraries read-only)
- **`cfd`** (Industrial `OpenFOAM` — `rhoPimpleFoam` compressible supersonic heating + `interFoam` 2-phase VOF liquid-metal free-surface flow)
- **`optics`** (Official JYFL `IBSimu 1.0.6dev` C++ self-consistent 3D/cylindrical Boltzmann plasma-meniscus extraction solver)

Includes a reusable **`beam_source.py` (`beam-fusion-source`)** 3D Monte Carlo deuteron slowing-down engine (ICRU49/Geant4 electronic stopping + Ziegler nuclear stopping + Bohr/Chu straggling + Molière multiple Coulomb scattering + exact relativistic 2-body D–T kinematics + exact Kulsrud 1982 spin-polarized emission) exporting native **OpenMC `FileSource` HDF5** files.

---

## Six Verified Multiphysics Tracks

### 1. IPR 14-MeV 3D MC Validation, TiT Implantation Kinetics, 3D DAGMC Attenuation & R2S Shutdown Dose

![Track 1 IPR Benchmark and R2S Shutdown Dose](docs/figures/fig1_ipr_validation_and_r2s.png)

- **3D MC vs. Published IPR Experiments (`Vala et al., Fusion Eng. Des. 217, 2025`):** Zero-fudge-factor 3D deuteron transport reproduces rotating 270 Ci TiT (`1.14×10¹² n/s` pure $D^+$ vs. `9.59×10¹¹ n/s` unseparated `78.6:16.4:5.0%` ECRIS mix — a **`-15.5%`** molecular-ion yield penalty) and stationary 48.6 Ci TiT sweeps (`Figs. 15, 16, 19, 20`), with relativistic neutron energy shifting from **`14.76 MeV` forward ($0^\circ$)** to **`13.41 MeV` backward ($180^\circ$)**.
- **Coupled TiT Thermal + $D$-for-$T$ Implantation Kinetics (`250 keV, 8 mA`):**
  - Rotating target: **`103.9 °C`** (`safe`), **`8.62 h`** half-life (governed by $D$-for-$T$ local mixing, reaching `4.8%` D–D fraction at 24 h).
  - Stationary target: **`213.6 °C`** (`cliff` $>200\,^\circ\text{C}$), **`10.4 min`** half-life (catastrophic Arrhenius thermal desorption).
- **3D CadQuery → Conformal Gmsh DAGMC → OpenMC 0.16 Target Head (`Cu + H₂O + SS316L`):**
  - Forward $0^\circ$ uncollided fast (`>13 MeV`) transmission is **`0.880` (`-12.0%`)** while total neutron flux ratio rises to **`1.171` (`+17.1%`)** from `Cu/Fe(n,2n)` multiplication + down-scattering; $150^\circ$ AAD port fast transmission is **`0.900`**.
  - **R2S Shutdown Maintenance Dose at 30 cm (`100 h` run at `1.44×10¹² n/s`):** **`48.7 mSv/hr`** at shutdown ($^{62}\text{Cu}$) $\to$ **`20.5 mSv/hr`** at 1 h ($^{56}\text{Mn}$/$^{64}\text{Cu}$) $\to$ **`1.08 mSv/hr`** at 24 h $\to$ **`171 µSv/hr`** at 7 days ($^{58}\text{Co}$ in SS316 housing).

---

### 2. OpenFOAM 2-Way Coupled Supersonic $T_2$ Gas-Jet Thermal Blooming (SHINE / Phoenix Class)

![Track 2 OpenFOAM Supersonic T2 Gas-Jet Thermal Blooming](docs/figures/fig2_openfoam_gas_jet_blooming.png)

Iteratively couples axisymmetric `OpenFOAM` `rhoPimpleFoam` (`transonic yes`, Mach 3.0 $T_2$ jet at `2500 Pa, 150 K`) to 3D MC deuteron heating via under-relaxed Picard iteration ($\omega = 0.55$, converging in `5–6` iterations to `< 2.3%` L2 residual with zero oscillation):

| 300 keV $D^+$ Power | Core Min $\rho/\rho_0$ | Core Peak $T$ | 2-Way vs. 1-Way Yield Drop | Beam Burn-Through | Peak Core $Kn$ ($< 0.05$ valid) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0 kW` (cold) | `1.000` | `150 K` | `0.0%` | `0.0%` | `0.0001` |
| `5 kW` | `0.369` | `493 K` | **`-15.1%`** | `27.2%` | `0.0004` |
| `15 kW` | `0.180` | `1,180 K` | **`-56.8%`** | `52.9%` | `0.0008` |
| `30 kW` | `0.110` | `2,213 K` | **`-72.5%`** | `66.3%` | `0.0012` |
| `60 kW` | `0.064` | `4,464 K` | **`-82.1%`** | `76.2%` | `0.0021` |
| `100 kW` | `0.042` | `7,670 K` | **`-86.7%`** | `81.6%` | `0.0033` |

Naive frozen-density gas-target models over-predict yield by **`4–7×`** at high CW beam power once thermal blooming rarefies the jet core by `10–24×`.

---

### 3. OpenFOAM `interFoam` Liquid-Li Curved-Backplate VOF Jet & Subsurface Boiling Cliff (IFMIF-DONES Class)

![Track 3 OpenFOAM Liquid-Li Boiling Cliff](docs/figures/fig3_openfoam_liquid_li_boiling.png)

2D curved annular-sector `OpenFOAM` `interFoam` VOF runs (`h = 25 mm`, concave backplate `R = 0.25 m`, `250 °C` inlet) coupled to depth-resolved `40 MeV` $D^+$ Bragg-peak heating (`19.0 mm` subsurface depth) and NIST/Ohse liquid-Li vapor pressure $P_{\text{sat}}(T)$:

| Jet Velocity | CFD Film Height | Backplate $P_{\text{CFD}}$ | Analytic $\rho v^2 h/R$ | 10 MW Peak $T$ / Subcooling Margin | Cavitation-Free CW Ceiling |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `10 m/s` | `25.5 mm` | **`5.27 kPa`** | `5.10 kPa` (`+3.3%`) | `570 °C` / `+210 °C` | **`22.5 MW`** |
| `15 m/s` (IFMIF ref.) | `25.5 mm` | **`11.92 kPa`** | `11.47 kPa` (`+3.9%`) | `468 °C` / `+231 °C` | **`36.3 MW`** |
| `20 m/s` | `24.4 mm` | **`21.21 kPa`** | `20.40 kPa` (`+4.0%`) | `415 °C` / `+242 °C` | **`51.2 MW`** |

---

### 4. Official JYFL `IBSimu` Self-Consistent ECRIS $D^+$ Extraction & Perveance Curve

![Track 4 IBSimu Extraction Optics](docs/figures/fig4_ibsimu_perveance_vcurve.png)

Compiled native ARM64 C++ `IBSimu 1.0.6dev` axisymmetric (`MODE_CYL`) 3-electrode column (`+30 kV` $45^\circ$ Pierce plasma electrode with nonlinear Boltzmann plasma meniscus, `-2 kV` electron repeller, `0 V` ground; Child–Langmuir limit `55.2 mA`):
- Matched perveance window around IPR's `8–15 mA` operating band achieves minimum emittance at **`11 mA`** (`0.045 π·mm·mrad` neutralized $f_e = 0.85$ vs. `0.054` unneutralized) before space-charge meniscus bulging collapses aperture transmission to **`< 15%`** at `36 mA`.

---

### 5. OpenMC 6D Anisotropy Impact on Medical Targets, SHINE Subcritical $^{99}\text{Mo}$ Hybrid & ICRP-116 Bunker Shielding

![Track 5 OpenMC Medical Hybrid and Bunker](docs/figures/fig5_openmc_medical_hybrid_bunker.png)

- **Compact Medical Targets (`arXiv:2609.19166`):** Replacing the standard monoenergetic `14.1 MeV` isotropic disc with a real **300 keV relativistic 6D beam-target `FileSource`** **reduces** actinide $(n,2n)$ yield by **`-10.9%` ($^{232}\text{Th}$)**, **`-5.2%` ($^{230}\text{Th}$)**, and **`-7.7%` ($^{237}\text{Np}$)** because the forward `15.2 MeV` kinematic boost pushes neutrons past the actinide $(n,2n)$ peak into competing $(n,3n)$ and higher-chance fission channels. Adding spin polarization ($P_D = P_T = 0.85$, $\mathbf{B} \perp \text{beam}$) turns that into a **`+20.1%` to `+31.1%`** fixed-beam production gain.
- **SHINE Subcritical LEU Uranyl-Sulfate Tank (`19.75%` $^{235}\text{U}$, real 6D gas-target `FileSource`):** Criticality scan crosses $k_{\text{eff}} = 1$ near `147 g U/L`; design point at **`128.0 g U/L`** yields **`k_eff = 0.9558 ± 0.0016`**, subcritical multiplication **`M = 16.50`**, **`9.2 kWth`** fission power, and **`87` 6-day Ci $^{99}\text{Mo}$** per 5.5-day batch at `5×10¹³ n/s`.
- **Coupled $n$–$\gamma$ Bunker ICRP-116 AP Shielding (`10¹⁴ n/s`, `20 cm` B-PE + concrete + `5 cm` Pb):** Concrete tenth-value layer **`TVL = 32.5 cm`**; requires **`223 cm`** concrete for `10 µSv/hr` occupational and **`266 cm`** for `0.5 µSv/hr` public limits (secondary capture gammas grow to `24%` of exterior dose at `160 cm`).

---

### 6. Cold Target $\to$ GDT Mirror $\to$ TCT Wet-Wood Burner $Q$-Scaling Bridge (2D Implicit Fokker–Planck)

![Track 6 Cold to Plasma Q Bridge](docs/figures/fig6_cold_to_plasma_q_bridge.png)

Implicit sparse finite-volume 2D $(v, \mu)$ Rosenbluth–Fokker–Planck solver with exact Chandrasekhar dynamical friction and loss-cone-aligned absorbing boundaries bridging bound-electron stopping ($T_e = 0$) to hot target plasmas ($T_e \le 25\text{ keV}$):

| Regime | Operating Point | $Q_{\text{beam}}$ | Electron Drag Split | Mirror Loss-Cone Escape |
| :--- | :--- | ---: | ---: | ---: |
| Cold Solid TiT$_{1.5}$ | `250 keV` $D^+$ (ICRU49) | `0.0011` | `100%` (bound) | — |
| Cold Pure $T_2$ Gas | `180 keV` $D^+$ (ICRU49) | `0.0083` | `100%` (bound) | — |
| Novosibirsk GDT | `65 keV`, $T_e = 0.5\text{ keV}$, $R_m = 12$ | `0.026` | `74.2%` | `46.8%` |
| WHAM / Realta VNS | `120 keV`, $T_e = 1.5\text{ keV}$, $R_m = 20$ | `0.263` | `61.2%` | `47.2%` |
| High-$T_e$ Spin-Pol Mirror VNS | `180 keV`, $T_e = 4.0\text{ keV}$, $R_m = 20$, $P=0.85$ | **`0.990`** | `44.9%` | `46.1%` |
| TCT Wet-Wood Burner (Unpol) | `180 keV`, $T_e = 10\text{ keV}$ (closed field) | **`1.222`** | `18.5%` | `0.0%` |
| TCT Wet-Wood Burner (Spin-Pol) | `180 keV`, $T_e = 15\text{ keV}$, $P=0.85$ | **`1.829`** | `11.4%` | `0.0%` |

Scientific breakeven ($Q_{\text{beam}} = 1$) in TCT drops from **$T_e = 6.31\text{ keV}$** unpolarized to **$T_e = 3.81\text{ keV}$** (`-40%`) with $P_D = P_T = 0.85$ spin polarization.

Full machine-readable outputs live in [docs/sota_benchmark_report.json](docs/sota_benchmark_report.json).

---

## High-Throughput Lever Studies (Novel Studies A–E)

Five follow-on coupled studies press directly on the physical and engineering levers that maximize **neutron flux, target reaction throughput, and useful isotope output per kW of beam power** — full JSON in [docs/novel_studies_report.json](docs/novel_studies_report.json):

![Master High-Throughput Lever Ranking](docs/figures/novel_synthesis_throughput_levers.png)

1. **Study A — 6D Anisotropic & Spin-Polarized Target-Geometry Optimization (`OpenMC 0.16` 39-case matrix):**
   ![Novel Study A](docs/figures/novel_a_medical_6d_levers.png)
   - Replacing a `0°` forward slab with an **equatorial `90°` cylindrical sleeve + spin polarization ($\mathbf{B} \parallel \text{beam}$, $P = 0.85$)** multiplies $(n,2n)$ reactions per kW of beam power by **`3.14×` ($^{232}\text{Th}$)**, **`2.91×` ($^{230}\text{Th}$)**, and **`1.94×` (subcritical $^{237}\text{Np}$)**.
   - **Optimal beam voltage for reactions/kW is `220 keV`** (above `220 keV`, HV power cost outpaces thick-target yield).
   - **Backward `180°` (`13.2 MeV`) wins radiochemical purity** across all three actinides (`+7.5` to `+13.3 pts`: $^{232}\text{Th}$ jumps from `38.7% → 52.0%`) by sitting right on the $(n,2n)$ peak while suppressing $(n,3n)$ and fission.

2. **Study B — 3-Code Closed Loop (`OpenFOAM rhoPimpleFoam` $\to$ 6D MC $\to$ `OpenMC` SHINE $^{99}\text{Mo}$ Tank):**
   ![Novel Study B](docs/figures/novel_b_blooming_hybrid_loop.png)
   - At `60 kW`, **tripling plenum pressure (`2.5 → 7.5 kPa`)** lifts single-unit $^{99}\text{Mo}$ throughput **`5.11×`** (`49.7 → 253.8` 6-day Ci, `0.83 → 4.23 Ci/kW`), beating Mach `1.5×` (`3.0 → 4.5`, only **`1.37×`**); combining `M = 4.0 + 7.5 kPa` at `100 kW` delivers **`6.61×`** (**`403.8` 6-day Ci/batch**, `42.7 kWth`).
   - **Coupled Source-Importance Discovery:** At `2.5 kPa`, thermal blooming cuts subcritical source importance $\psi^*$ (`-4%` to `-5%`) via axial end leakage; at `7.5 kPa`, moderate blooming **improves $\psi^*$ (`+1.7%` to `+2.3%`)** by centering the Bragg peak onto the TSV midplane and flattening axial fission peaking (`1.42 → 1.40`).

3. **Study C — Native `OpenFOAM dsmcFoam` Rarefied Aperture Leakage & Tritium-Inventory Pareto:**
   ![Novel Study C](docs/figures/novel_c_dsmc_pumping_pareto.png)
   - Tightening beam aperture radius from `8 mm` to `3 mm` cuts rarefied $T_2$ leakage **`9.7×`** (`99.6 → 10.25 Pa·m³/s`, Roots pump `1,992 → 205 L/s`), making low-emittance `IBSimu` focusing the enabler for high-pressure gas targets.
   - Raising plenum pressure (`2.5 → 7.5 kPa`) **improves** neutron yield per kCi of site tritium inventory by **`+69%`** (`1.17×10¹⁰ → 1.98×10¹⁰ n/s/kCi`, peaking at `2.38×10¹⁰`), whereas raising Mach alone degrades it (`1.10×10¹⁰`).

4. **Study D — 3D DAGMC Low-Activation Target-Head Co-Design (Thermal Cliff vs. R2S Duty Factor):**
   ![Novel Study D](docs/figures/novel_d_low_activation_head.png)
   - **`Be + SiC` doubles (`1.99×`) effective weekly forward neutron fluence** (`1.08×10¹⁸` vs. `5.42×10¹⁷ n/wk` for `Cu + SS316`) even at lower peak thermal power (`3.08` vs. `3.93 kW`), by collapsing mandatory cooldown before a `<1 mSv/hr` hands-on swap from **`16.7 h` to `14 min`** (`93.1%` vs. `36.7%` duty factor) while preserving `1.095×` forward flux multiplication via `Be(n,2n)`.
   - **`Al-6061` is a 14-MeV maintenance trap:** $^{27}\text{Al}(n,\alpha){}^{24}\text{Na}$ (`15 h`, `1.37 + 2.75 MeV` gammas) drives `24 h` dose to `21.8 mSv/hr`, crashing duty factor to `12.5%`.

5. **Study E — Axial Sloshing-Ion Mirror VNS vs. 3D-Port Tokamak (`OpenMC JENDL-5`):**
   ![Novel Study E](docs/figures/novel_e_gdt_vns_vs_tokamak.png)
   - Bounce-averaged `45°` NBI sloshing ions ($R_m = 16$) + spin polarization ($\mathbf{B} \parallel \hat{z}$, $P = 0.85$) cut axial mirror-throat neutron leakage `22.4% → 6.3%`, reaching **`TBR = 1.169`** and **`2,102 kg Au / GW_fus·yr`** on the exact `arXiv:2507.13461` LiHg+FLiBe blanket (beating the realistic 3D-port tokamak's `TBR = 0.799–0.849`, `1,453 kg/GW_fus·yr`), and concentrate fixed-NBI $^{229}\text{Th}$/$^{225}\text{Ac}$ output **`1.94×`** inside a `50 cm` turning-point medical sleeve.

---

## Architecture & Quick Start (OrbStack ARM64)

```text
beam_driven_fusion/
├── constants.py        # AME2020 nuclear masses, CODATA constants, published IPR datasets
├── nuclear.py          # Bosch-Hale D-T/D-D, ICRU49/Ziegler stopping, relativistic kinematics, Kulsrud spin PDF
├── beam_source.py      # 3D MC deuteron transport -> 6D OpenMC FileSource HDF5 exporter
├── tit_kinetics.py     # Track 1A: Coupled TiT thermal conduction + D-implantation + Arrhenius desorption
├── ipr_neutronics.py   # Track 1B: CadQuery IPR target head -> Gmsh DAGMC -> OpenMC 0.16 + R2S dose
├── gas_jet_cfd.py      # Track 2: OpenFOAM rhoPimpleFoam 2-way coupled supersonic T2 blooming + Kn check
├── liquid_li_cfd.py    # Track 3: OpenFOAM interFoam curved-backplate VOF + Bragg-peak boiling cliff
├── ion_optics.py       # Track 4: Compiled JYFL IBSimu C++ ECRIS extraction + perveance V-curve
├── medical_targets.py  # Track 5A: arXiv:2609.19166 compact medical targets under real 6D sources
├── hybrid_bunker.py    # Track 5B: SHINE subcritical LEU Mo-99 tank + coupled n-gamma ICRP-116 bunker
├── plasma_bridge.py    # Track 6: 2D (v, mu) implicit Rosenbluth-Fokker-Planck GDT/TCT Q-scaling ladder
├── plotting.py         # Publication figures for all 6 tracks
└── cli.py              # Unified CLI across all tracks
```

```bash
# 1. Build the OpenFOAM CFD & JYFL IBSimu optics containers in OrbStack
#    (reuses marathon-neutronics:latest and read-only /nuclear-data mount)
docker build -f docker/Dockerfile.cfd -t beam-fusion-cfd:latest .
docker build -f docker/Dockerfile.optics -t beam-fusion-optics:latest .

# 2. Run physics & invariant verification tests (8 tests)
./run_neutronics.sh python -m pytest -v tests/

# 3. Reproduce the entire 6-track SOTA suite and all 6 figures
./scripts/run_sota_suite.sh
```

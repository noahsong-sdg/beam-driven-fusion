# Beam-Driven D–T Fusion Multiphysics Suite

Reproducible 3D multiphysics simulation suite for **beam-driven D–T fusion** focused on maximizing **14-MeV neutron flux ($\Phi_{>8\text{ MeV}}$), target lifetime/duty factor, and isotope transmutation throughput** across cold solid/gas/liquid accelerator targets through sub-breakeven compact HTS mirror plasmas. Built across **three native `linux/arm64` OrbStack containers** orchestrated from a single Python CLI:

- **`neutronics`** (`OpenMC 0.16` DAGMC/Embree + `openmc.deplete` R2S + `WeightWindows` + `CadQuery` + `cad-to-dagmc` + `Gmsh`, mounting JENDL-5 / ENDF/B-VIII.0 / FENDL-3.2 libraries read-only)
- **`cfd`** (Industrial `OpenFOAM` — `rhoPimpleFoam` compressible supersonic heating & continuum choked orifices + `interFoam` `kOmegaSST` 2-phase VOF liquid-metal free-surface flow + `dsmcFoam` rarefied Stage 2–3 differential pumping at $Kn \ge 0.05$)
- **`optics`** (Official JYFL `IBSimu 1.0.6dev` C++ self-consistent 3D/cylindrical Boltzmann plasma-meniscus extraction solver with `87.5 mT` divergence-free ECRIS solenoid field and true Cartesian `EmittanceConv`)

Includes a reusable **`beam_source.py` (`beam-fusion-source`)** 3D Monte Carlo deuteron slowing-down engine (ICRU49/Geant4 electronic stopping + Ziegler nuclear stopping + smoothly vanishing Chu/Bohr straggling + exact small-angle elastic nuclear-scattering transport variance + exact relativistic 2-body D–T kinematics + exact Kulsrud 1982 spin-polarized emission) exporting native **OpenMC `FileSource` HDF5** files.

---

## Six Post-Audit Verified Multiphysics Tracks

### 1. IPR 14-MeV 3D MC Validation, TiT Implantation Kinetics, 3D DAGMC Attenuation & Genuine OpenMC R2S Shutdown Dose

![Track 1 IPR Benchmark and R2S Shutdown Dose](docs/figures/fig1_ipr_validation_and_r2s.png)

- **3D MC vs. Published IPR Experiments (`Vala et al., Fusion Eng. Des. 217, 2025`):** 3D deuteron transport (using calibrated effective surface-conditioning parameters `dead_layer = 0.28–0.29 µm`, `bulk_retention = 0.35` stationary / `1.0` rotating fitted to IPR conditioning data) reproduces rotating 270 Ci TiT (`1.14×10¹² n/s` pure $D^+$ vs. `9.62×10¹¹ n/s` unseparated `78.6:16.4:5.0%` ECRIS mix — a **`-15.5%`** molecular-ion yield penalty) and stationary 48.6 Ci TiT sweeps (`Figs. 15, 16, 19, 20`), with relativistic neutron energy shifting from **`14.76 MeV` forward ($0^\circ$)** to **`13.42 MeV` backward ($180^\circ$)**.
- **Coupled TiT Thermal + $D$-for-$T$ Implantation Kinetics (`250 keV, 8 mA`, unified rotating annulus `39.6 cm²`):**
  - Rotating target: **`103.9 °C`** peak flash (`55.8 °C` bulk, `2.05%` dwell-weighted Arrhenius desorption, `safe`), **`3.23 h`** half-life (governed by $D$-for-$T$ local mixing).
  - Stationary target: **`213.6 °C`** (`cliff` $>200\,^\circ\text{C}$), **`10.1 min`** half-life (catastrophic Arrhenius thermal desorption).
- **3D CadQuery → Conformal Gmsh DAGMC → Genuine OpenMC 0.16 R2S (`Cu + H₂O + SS316L` with `500 wppm` Co):**
  - Forward $0^\circ$ uncollided fast (`>13 MeV`) transmission is **`0.884 ± 0.012`** while total neutron flux ratio rises to **`1.152 ± 0.015`** from `Cu/Fe(n,2n)` multiplication + down-scattering; $150^\circ$ AAD port fast transmission is **`0.900 ± 0.003`**.
  - **Genuine 2-Step OpenMC R2S Shutdown Dose at 30 cm (`100 h` run at `1.14×10¹² n/s`, `IndependentOperator` + `chain_endfb80_fast.xml` + 3D self-shielded `photon_transport=True`, ICRP-116 AP):** **`30.70 ± 0.06 mSv/hr`** at shutdown ($^{62}\text{Cu}$) $\to$ **`10.39 ± 0.02 mSv/hr`** at 1 h ($^{56}\text{Mn}$/$^{64}\text{Cu}$) $\to$ **`0.894 ± 0.002 mSv/hr`** at 24 h $\to$ **`0.162 ± 0.0003 mSv/hr`** at 7 days $\to$ **`0.118 ± 0.0002 mSv/hr`** at 30 days ($^{58}\text{Co}$/$^{60}\text{Co}$).

---

### 2. OpenFOAM 2-Way Coupled Supersonic $T_2$ Gas-Jet Thermal Blooming (SHINE / Phoenix Class)

![Track 2 OpenFOAM Supersonic T2 Gas-Jet Thermal Blooming](docs/figures/fig2_openfoam_gas_jet_blooming.png)

Iteratively couples axisymmetric `OpenFOAM` `rhoPimpleFoam` (open `waveTransmissive`/`inletOutlet` free-jet farfield, Mach 3.0 cryogenic $T_2$ jet at static exit pressure `8.0 kPa` / stagnation plenum `2.94 bar`, `150 K`, `r_core = 15 mm`, `Q_choke = 47.3 kW`) to 2D radial-axial 3D-MC deuteron heating via under-relaxed Picard iteration ($\omega = 0.55$, `< 1.5%` residual, strictly unchoked & sub-dissociation `T < 2,500 K` across all points):

| 300 keV $D^+$ Power | Core Min $\rho/\rho_0$ | Core Peak $T$ | Core Min Mach | Mean Stopping Range ($1\text{-way} \to 2\text{-way}$) | Mass / Energy Conservation Error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0 kW` (cold) | `1.000` | `150.0 K` | `3.00` | — | `0.000%` / `0.00%` |
| `2 kW` | `0.867` | `172.0 K` | `2.80` | `7.42 → 7.69 cm` | `0.040%` / `8.32%` |
| `5 kW` | `0.716` | `207.4 K` | `2.56` | `7.42 → 8.11 cm` | `0.152%` / `13.71%` |
| `10 kW` | `0.533` | `274.9 K` | `2.23` | `7.42 → 8.88 cm` | `0.056%` / `2.42%` |
| `20 kW` | `0.318` | `450.1 K` | `1.77` | `7.43 → 10.91 cm` (`+47%`) | `0.011%` / `0.15%` |

*Note on low-power energy-balance percentages: the incoming Mach-3 jet carries `357 kW` of total enthalpy flux (`H_in`), so the `8.32%` (`2 kW`) and `13.71%` (`5 kW`) ratios relative to `Q_dep` equal only **`0.05%` and `0.19%` of total jet enthalpy** amplified by `(\Delta\dot{m}\cdot h_{0,\text{in}}) / Q_{\text{dep}}`.*

---

### 3. OpenFOAM `interFoam` (`kOmegaSST`) Liquid-Li Curved-Backplate VOF Jet & Evaporation vs. Boiling Limits (IFMIF-DONES Class)

![Track 3 OpenFOAM Liquid-Li Boiling Cliff](docs/figures/fig3_openfoam_liquid_li_boiling.png)

2D curved annular-sector `OpenFOAM` `interFoam` VOF runs (`kOmegaSST` RANS turbulence at $Re \approx 5\times 10^5$, `noSlip` concave backplate `R = 0.25 m`, `h = 25 mm`, `250 °C` inlet) coupled to direct ICRU49/Bethe–Bloch `40 MeV` $D^+$ CSDA Bragg heating (`R_CSDA = 20.0 mm`, `0.001%` energy conservation error on `ny = 120`) and BOTH real **`10⁻³ Pa` accelerator headspace vacuum evaporation (`T_surf < 341.1 °C`)** AND subsurface centrifugal boiling limits:

| Jet Velocity | CFD Film Height | Backplate $P_{\text{CFD}}$ | Analytic $\rho v^2 \ln(R/(R-h))$ | 10 MW Surface / Bragg Peak $T$ | `10⁻³ Pa` Evap-Limited Ceiling | Subsurface Boiling Ceiling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `10 m/s` | `24.2 mm` | **`5.36 kPa`** | `5.37 kPa` (`-0.3%`) | `312.4 °C` / `611.1 °C` | **`14.6 MW`** (binds!) | `20.1 MW` |
| `15 m/s` (IFMIF ref.) | `24.2 mm` | **`12.01 kPa`** | `12.09 kPa` (`-0.7%`) | `291.7 °C` / `507.7 °C` | **`21.9 MW`** (binds!) | `31.0 MW` |
| `20 m/s` | `24.2 mm` | **`21.32 kPa`** | `21.49 kPa` (`-0.8%`) | `281.3 °C` / `451.3 °C` | **`29.1 MW`** (binds!) | `42.5 MW` |

Enforcing the real `10⁻³ Pa` accelerator vacuum headspace limit proves that **free-surface lithium evaporation (`341 °C`) binds ~30% earlier than subsurface centrifugal boiling** across every jet velocity.

---

### 4. Official JYFL `IBSimu` Self-Consistent ECRIS $D^+$ Extraction & Perveance Curve

![Track 4 IBSimu Extraction Optics](docs/figures/fig4_ibsimu_perveance_vcurve.png)

Compiled native ARM64 C++ `IBSimu 1.0.6dev` axisymmetric (`MODE_CYL`, `h = 0.125 mm`) 4-electrode accel–decel column (`+30 kV` enclosed plasma chamber + $45^\circ$ Pierce chamfer, `-2 kV` puller [`32 kV` gap, `I_CL = 76.97 mA`], `-4 kV` electron suppressor, `0 V` ground; `87.5 mT` divergence-free axial ECRIS solenoid field; downstream-only space-charge compensation `z > 42 mm`; true Cartesian **`EmittanceConv`**; `20` Vlasov–Poisson iterations converging to `Δφ/V ≤ 6.3×10⁻⁵`):
- Achieves **`99.2%` transmission at IPR nominal `11 mA`** (`ε_n,rms = 0.155 π·mm·mrad` neutralized vs. `0.175` unneutralized) and **`100.0%` transmission from `15–60 mA`**, hitting a crisp exit beam waist minimum (`r_rms = 2.75 mm`) at **`28 mA`** (`~0.36 I_CL`) and minimum unneutralized emittance (`0.0826 π·mm·mrad`) at **`48 mA`** before turning back up at `60 mA`.

---

### 5. OpenMC 6D Anisotropy Impact on Medical Targets, SHINE Subcritical $^{99}\text{Mo}$ Hybrid & Weight-Windowed ICRP-116 Bunker Shielding

![Track 5 OpenMC Medical Hybrid and Bunker](docs/figures/fig5_openmc_medical_hybrid_bunker.png)

- **Compact Medical Targets (`arXiv:2609.19166`):** Replacing the monoenergetic `14.1 MeV` isotropic disc with a real **300 keV relativistic 6D solid-TiT `FileSource`** reduces actinide $(n,2n)$ yield by **`-10.55 ± 0.24%` ($^{232}\text{Th}$)**, **`-4.96 ± 0.24%` ($^{230}\text{Th}$)**, and **`-7.34 ± 0.20%` ($^{237}\text{Np}$)**. Using a physically realizable **cryogenic polarized $T_2$ gas target** (`30 K, 200 kPa`, $P_D = P_T = 0.85$, $\mathbf{B} \perp \text{beam}$; solid TiT cannot hold nuclear polarization under kW heating) lifts fixed-beam $(n,2n)$ output **`+34.3%` to `+42.3%`** over unpolarized $T_2$ gas (`5.9–6.2×` over solid TiT including the `4.4×` bound-electron stopping advantage of pure $T_2$).
- **SHINE Subcritical LEU Uranyl-Sulfate Tank (exact `19.75 wt%` = `19.952 at%` $^{235}\text{U}$, coupled `photon_transport=True`):** Design point at **`125.3 g U/L`** yields **`k_eff = 0.9549 ± 0.0015`**, subcritical multiplication **`M = 15.59 ± 0.20`**, **`9.50 ± 0.12 kWth`** (`197.8 MeV/fission` coupled vs. `197.4 MeV/fission` local), and **`82.1 ± 1.1` 6-day Ci $^{99}\text{Mo}$** per 5.5-day batch at `5×10¹³ n/s`.
- **Weight-Windowed Coupled $n$–$\gamma$ Bunker Shielding (`10¹⁴ n/s`, `20 cm` B-PE + `40–200 cm` concrete + `5 cm` Pb):** 2-group energy-binned spherical neutron + photon `openmc.WeightWindows` yield hardened `80–200 cm` concrete **`TVL = 28.37 ± 0.47 cm`**; with exact `(r_0/r(x))²` geometric attenuation, `10 µSv/hr` occupational requires **`195.6 cm`** concrete and `0.5 µSv/hr` public requires **`230.4 cm`** (`160–200 cm` exterior total dose `1σ` statistical uncertainty is `25–26%`; `40–120 cm` is `1.1–7.4%`).

---

### 6. Maximum 14-MeV Neutron Flux Frontier & OpenMC (JENDL-5.0) Spectrum Shootout

![Track 6 Maximum 14-MeV Neutron Flux Frontier and OpenMC Spectrum Shootout](docs/figures/fig6_cold_to_plasma_q_bridge.png)

Re-centered around **transmutation flux ($\Phi_{>8\text{ MeV}}$ [n/cm²/s]) and annual isotope output rather than $Q_{\text{sci}} \ge 1$**, combining our verified **2D Chang–Cooper Rosenbluth–Fokker–Planck engine** (`plasma_bridge.py`: Dawson–Furth–Tenney 1971 `Q_TCT(180 keV, 10 keV) = 2.085`, breakeven `T_e = 3.93 keV` unpol / `2.91 keV` spin-pol, exact `1.0000` particle conservation) with **10 real OpenMC JENDL-5.0 spectrum/multiplier transport runs**:

| Architecture | Duty-Avg Yield $\dot{N}$ [n/s] | Duty-Avg Local $\Phi_{>8\text{ MeV}}$ [n/cm²/s] | Duty Factor | $Q_{\text{beam}}$ | Binding Bottleneck |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Solid TiT (`Cu+SS316` IPR) | `1.74×10¹¹` | `1.54×10⁹` | `8.2%` | `0.0011` | `200 °C` desorption + `112 h` R2S cooldown |
| Solid `ScT₂` + `Be/SiC` Head | `3.74×10¹²` | `3.31×10¹⁰` | `89.5%` | `0.0011` | `450 °C` `ScT₂` limit + Be H/D blistering |
| Supersonic $T_2$ Gas (`60 kW M4`) | `1.37×10¹⁴` | `1.70×10¹¹` | `85%` | `0.0076` | Rayleigh choking + `279 MCi` $T_2$ loop |
| 4-Beam Multiplexed $T_2$ Gas (`240 kW`) | `5.47×10¹⁴` | `4.36×10¹¹` | `85%` | `0.0076` | `4×` Stage-1 Roots pumping |
| `40 MeV D+` Liquid-Li (`10 MW` IFMIF) | `4.37×10¹⁶` | `5.20×10¹³` | `70%` | — | `10⁻³ Pa` Li evap (`21.9 MW` @ `15 m/s`) + `(n,3n)` tail |
| **Compact `20 T` HTS Mirror (Unpol)** | **`3.60×10¹⁸`** | **`7.69×10¹³`** | `85%` | **`0.60`** | Steady-state NBI + throat shielding |
| **Compact `20 T` HTS Mirror (Spin `0.85`)** | **`4.90×10¹⁸`** | **`1.05×10¹⁴`** | `85%` | **`0.81`** | Polarized NBI throughput |
| 3D-Ported Tokamak (`500 MW_fus` Ref) | `1.33×10²⁰` | `5.99×10¹³` | `75%` | `10.0` | Multi-$B capex + port TBR penalty (`0.80–0.85`) |

- **Sub-Breakeven HTS Mirror Beats Tokamak on Local 14.1 MeV Flux:** At just `20 MW` NBI (`Q_beam = 0.60–0.81`, zero tokamak ignition needed), a compact `20 T` REBCO GDT-VNS mirror (`R_wall = 33 cm`) delivers **`1.23×10¹⁴ n/cm²/s` peak (`1.05×10¹⁴` duty-avg) of pure 14.1 MeV neutrons** at the sloshing turning point — **`1.54×` higher peak (`1.75×` higher duty-avg) local flux than a `500 MW_fus` tokamak wall (`7.98×10¹³`)**.
- **OpenMC (JENDL-5.0) Multiplier Trap & Spectrum Shootout (identical $4\pi$ `10 cm` shell, per source neutron):**
  - **10 cm `Be` pre-multiplier (`1.71×` total neutrons):** **HURTS** high-threshold $(n,2n)$ — cuts $^{230}\text{Th}(n,2n)$ to **`0.615×`** (purity drops `43.6% → 16.4%`) and $^{198}\text{Hg}(n,2n)$ to **`0.508×`** (`83.9% → 53.4%`) by moderating neutrons below the `6.8 / 8.5 MeV` thresholds!
  - **SHINE-class LEU booster:** cuts $^{230}\text{Th}(n,2n)$ to **`0.589×`** (`11.5%` purity) and $^{198}\text{Hg}(n,2n)$ to **`0.533×`** — thermal fission multipliers help $^{99}\text{Mo}$ / $(n,\gamma)$, never threshold $(n,2n)$.
  - **`40 MeV D–Li` stripping:** **`0.468×`** bare D–T on $^{198}\text{Hg}(n,2n)$ (`E_max = 200 MeV` JENDL-5) with **`5.0%` parasitic $^{198}\text{Hg}(n,3n)$** (vs. `0.00%` for pure 14.1 MeV D–T); `0.412×` on $^{230}\text{Th}$ (`≤ 20 MeV` library band; omitted `16%` `> 20 MeV` tail further worsens $(n,3n)/(n,4n)$ impurities).
  - **`500 MeV p–Pb` spallation:** only **`0.090×`** on $^{198}\text{Hg}$ and **`0.151×`** on $^{230}\text{Th}$ because `90%` of neutrons are `~2 MeV` evaporation.

Full machine-readable outputs live in [docs/sota_benchmark_report.json](docs/sota_benchmark_report.json).

---

## High-Throughput Lever Studies (Novel Studies A–F)

Six follow-on coupled studies press directly on the levers governing **throughput, purity, pumping, duty factor, breeding, and Marathon-class in-situ regenerated solid `LiT` radiopharma targets** — full JSON in [docs/novel_studies_report.json](docs/novel_studies_report.json):

![Master High-Throughput Lever Ranking](docs/figures/novel_synthesis_throughput_levers.png)

1. **Study A — 6D Anisotropic & Spin-Polarized Target-Geometry Optimization (`OpenMC 0.16`, Cryogenic $T_2$ Gas):**
   ![Novel Study A](docs/figures/novel_a_medical_6d_levers.png)
   - Replacing a `0°` forward slab (`460 kg`, `0.49 × 4π`) with an **equatorial `90°` cylindrical sleeve (`795 kg`, `0.985 × 4π`) + spin polarization ($\mathbf{B} \parallel \text{beam}$, $P = 0.85$)** multiplies $(n,2n)$ per kW of beam by **`3.16×` ($^{232}\text{Th}$)**, **`2.92×` ($^{230}\text{Th}$)**, and **`1.95×` ($^{237}\text{Np}$)** — explicitly decomposed into **`~1.96–2.00×` geometric coverage × `1.03–1.14×` kinematic energy × `1.361×` spin cross section × `1.036×` full-sleeve focusing** (on equal solid angle/mass $\Omega = \pi\text{ sr}$, pure $\sin^2\theta$ equatorial spin focusing is **`+35.8%`**).
   - **Optimal beam voltage is `220 keV`**; **backward `180°` (`13.3 MeV`) wins radiochemical purity** across all three actinides (matched-$\Omega$ $^{232}\text{Th}$ jumps `39.6% → 60.2%`).

2. **Study B — 3-Code Closed Loop (`OpenFOAM rhoPimpleFoam` $\to$ 6D MC $\to$ `800k`-History `OpenMC` SHINE $^{99}\text{Mo}$ Tank):**
   ![Novel Study B](docs/figures/novel_b_blooming_hybrid_loop.png)
   - All 6 scenarios run strictly unchoked (`Q/Q_choke = 0.21–0.63`, `M_min = 1.45–2.31`), sub-dissociation (`276–710 K`), with `< 0.03%` mass error, `< 0.85%` energy error, and `< 1.4%` Picard residuals.
   - At `800,000` OpenMC histories/run with independent seeds, blooming shifts in $\psi^*$ and axial peaking are **not statistically significant** (`< 3σ` across all unchoked scenarios). The real fluid-lever win is thermal headroom: combining **`2×` static exit pressure (`8 → 16 kPa`) + `Mach 3 → 4`** cuts `Q/Q_choke` from `0.63 → 0.24`, unlocking **`2×` beam power (`30 → 60 kW` at `448 K`)** for **`1.93×` single-unit $^{99}\text{Mo}$ (`305.2 Ci/batch`)**.

3. **Study C — Matched Dual-Regime `OpenFOAM` Pumping (`rhoPimpleFoam` Continuum + `dsmcFoam` Rarefied) & Full-Jet $T_2$ Pareto:**
   ![Novel Study C](docs/figures/novel_c_dsmc_pumping_pareto.png)
   - **Regime 1 (Stage 0→1 continuum choked orifice, `1.5–16 kPa`, $Kn \sim 10^{-4}$):** Solved with continuum `rhoPimpleFoam` (`C_d = 0.865–0.888`, `0.03–1.0%` mass error), giving `15,387 L/s` (`8 kPa`) to `30,798 L/s` (`16 kPa`) Stage-1 Roots pumping at `r_ap = 8 mm` (required to clear `σ_beam = 2.5 mm` without the `4.1–8.1 kW` lip-scraping overload seen at `r_ap = 5 mm`).
   - **Regime 2 (Stage 2→3 rarefied apertures, `1–20 Pa`, $Kn = 0.055–1.093$):** Solved with `dsmcFoam` strictly satisfying `Δx/λ = 0.135–0.450 ≤ 0.50` and `Δt/τ = 0.027–0.090 ≤ 0.33` across every point.
   - Full-jet closed-loop tritium inventory (`r_jet = 30 mm`, `60 s` loop) spans **`105.5 MCi` (`8 kPa, M3`) to `279.1 MCi` (`16 kPa, M4`)**.

4. **Study D — 3D DAGMC Low-Activation Target-Head Co-Design (Genuine OpenMC 0.16 R2S + Reactor-Grade Impurities):**
   ![Novel Study D](docs/figures/novel_d_low_activation_head.png)
   - Under genuine 3D OpenMC R2S (`< 0.1 mSv/hr` hands-on threshold, evaluated at each head's own operating yield with reactor-grade impurities: `500 wppm Co` in SS316L, S-65C Be, CVD SiC), **`Be + SiC` achieves `8.58×` higher effective weekly forward fluence** (`1.03×10¹⁸` vs. `1.20×10¹⁷ n/wk` for `Cu + SS316`) by collapsing cooldown from **`111.9 h` (`8.2%` duty)** to **`0.68 h` (`89.5%` duty)** (`0.020 mSv/hr` @ 1 h vs. `9.14 mSv/hr` for `Cu+SS316` and `41.4 mSv/hr` for `Al-6061` $^{24}\text{Na}$). Engineering caveats (Be toxicity, H/D blistering, water-corrosion cladding, and $^{9}\text{Be}(n,t){}^{3}\text{H}$ tritium production) are tracked explicitly in the report.

5. **Study E — Axial Sloshing-Ion Mirror VNS vs. 3D-Port Tokamak (`OpenMC JENDL-5.0`, Clean Uncontaminated Blankets):**
   ![Novel Study E](docs/figures/novel_e_gdt_vns_vs_tokamak.png)
   - On the **exact `tokamak-transmutation` radial build** (`5 mm W + 10 mm V + 210 mm 85% Hg [90% Hg-198] / 15% Li [90% Li-6] + 30 mm outer V + 600 mm FLiBe + 30 mm Eurofer97`, zero embedded thorium), sloshing `45°` NBI ($R_m = 16$) + spin polarization ($P = 0.85$) cuts plasma-throat leakage **`27.0%`** (`5.61% → 4.10%`), delivering **`TBR = 1.2037 ± 0.0013` portless (`1,962 ± 3 kg Au/GW_fus·yr`)** and **`TBR = 1.1853 ± 0.0013` with opposing `r = 25 cm` NBI ports (`1,868 ± 3 kg Au/GW_fus·yr`)** — beating the 3D-ported tokamak (`TBR = 0.799–0.849`, `1,453 kg/GW_fus·yr`).
   - In a **separate dedicated `10 cm` $^{230}\text{Th}$ turning-point sleeve**, sloshing concentrates reactions **`1.47×`** per source neutron (`2.06×` at fixed NBI power with spin polarization).

6. **Study F — Frontier Validation of In-Situ Regenerated Solid `LiT` vs. `ScT₂`/`TiT`, OpenMC $^{227}\text{Ac}$ Purity Trap & Cyclotron Economics (`C++17 ZBL-BCA` + `OpenMC 0.16` + `Saltelli–Sobol`):**
   ![Novel Study F Part 1](docs/figures/novel_f_lit_envelope_and_bca.png)
   ![Novel Study F Part 2](docs/figures/novel_f_radiopharma_purity_and_sobol.png)
   - **Blind Multi-Power Experimental Validation (30× power span, zero retuning):** Compiled C++17 ZBL Binary-Collision Approximation engine (`bca_zbl_kernel.cpp`, exact 8-point Gauss–Legendre CM scattering verified to **`2.18×10⁻¹³ rad`** against analytical Rutherford) reproduces **IPR (`2 kW`, `250 keV, 8 mA`)** within **`+0.43%`** (`1.145×10¹²` vs. `1.14×10¹² n/s`) AND **LLNL RTNS-II (`60 kW`, `400 keV, 150 mA` rotating `50 cm` `TiT₁.₈`)** within **`-5.4%`** (`3.79×10¹³` vs. `4.0×10¹³ n/s`; `109 h` half-life @ `η_repl = 0.25` vs. published `75–200 h`).
   - **Bragg-Peak Shell-Binding Law (`LiT` vs. `ScT₂` vs. `TiT₁.₅`):** Across `100–400 keV`, `LiT` beats `TiT₁.₅` by **`1.73–1.81×`** and `ScT₂` by only **`1.43–1.47×`** (peaking at **`200 keV`: `1.27×10¹² n/s/kW`**) — far below naive $Z$-ratio estimates (`~3–4×`) because Ti/Sc inner-shell electrons are tightly bound near the Bragg peak. `LiT`'s commercial edge therefore rests on **in-situ regeneration + 2.2× deeper stopping range (`3.29 µm`)**, not a `3–4×` stopping miracle.
   - **Coupled `LiT` Failure Envelope (Veleckis 1979 + Thermomechanics + Regeneration):**
     - A naive `15 cm, 1,500 rpm, 1 cm spot` `LiT` disc fails at **`9.35 kW`** (`6.18×10¹² n/s`) when flash heating (`414 °C`) triggers the Veleckis `Li–LiT` $\text{T}_2$ dissociation (`10⁻³ Pa` at `294 °C`) & free-Li HV flashover cliff.
     - Upgrading to an **RTNS-II-class `50 cm, 4,500 rpm, 2.5 cm` grazing-cone drum (`1,500 cm²` swept, `1.5 mm` `Mo-TZM` microchannels)** unlocks **`91.4 kW` continuous** (**`7.51×10¹³ n/s`**, `94.1%` duty, `3.95 h` cycle, **only `0.32 g` on-target tritium** — `90,000×` less than Study C's gas jet — feeding `1.3–3.1 g/day` `D/T` off-gas to a plasma centrifuge). However, elastic flash stress (`286 MPa` @ `50 kW` vs. `~20 MPa` tensile strength) proves continuous monolithic `LiT` films will micro-crack and require stress-compliant columnar/textured morphology.
     - **Li-Compatible Substrate R2S (`100 h @ 50 kW`, 30 cm):** `Cu` and `SS316L` are chemically disqualified by molten Li; between the two high-$k$ compatible refractory substrates, **Pure `W`** (`3.18 mSv/h` @ 1 h, `1.15` @ 24 h, `0.07` @ 30 d) cuts remote-cassette gamma dose **21–39×** vs. **`Mo-TZM`** (`67.5 mSv/h` @ 1 h, `44.6` @ 24 h from $^{99}\text{Mo}/^{96}\text{Nb}$).
   - **OpenMC (JENDL-5.0) $^{227}\text{Ac}$ Coolant-Thermalization Purity Trap & Multi-Library UQ:**
     - Standard **`H₂O` cooling** behind a close-coupled `100 g` $^{226}\text{Ra}$ target yields **`1.029%` $^{227}\text{Ac}/^{225}\text{Ac}$** (`10×` over the `0.10%` clinical limit — unsellable!). Even **`D₂O` (`0.640%`)** and **`H₂O + 1 mm Cd` (`0.642%`)** fail due to epithermal $^{226}\text{Ra}(n,\gamma)$ resonances. Eliminating hydrogenous coolant with **liquid `NaK-78` (`0.0257%`)** or **`5 MPa He` (`0.0223%`)** cuts $^{227}\text{Ac}$ by **`40–46×`**, passing clinical purity cleanly.
     - Multi-library UQ (`JENDL-5.0` vs. `ENDF/B-VIII.0`) agrees within `0.4%` on $^{226}\text{Ra}(n,2n)$ and $^{230}\text{Th}(n,2n)$ but reveals a **`-13.9%` spread on $^{232}\text{Th}(n,2n)$** ($^{212}\text{Pb}$ generator route).
   - **Commercial Reality Check vs. Boring Incumbents & Benchtop Experiment Prescription (`9,216`-eval Saltelli–Sobol):**
     - A single `50 kW` `LiT` head (`6.0 Ci/yr`, **`$1,024/mCi`**) sits slightly above an `18–20 MeV` proton cyclotron (`8.5 Ci/yr`, **`$807/mCi`**, `0 g` T₂); scaling to a **`200 kW` (`4×` head) `NaK`-cooled `LiT` plant** hits **`23.9 Ci/yr` at `$498/mCi`** (`-38%` vs. cyclotron, zero 14-day $^{226}\text{Ac}$ decay wait, `20 g` site tritium).
     - Sobol sensitivity proves **`LiT` thermal conductivity $k(T, \text{dpa})$ (`S_T = 0.70`)** dominates sustained neutron yield (`~70%` of variance), followed by **regeneration downtime (`S_T = 0.14`)** and **`LiT`/Mo contact conductance (`S_T = 0.11`)** — pinpointing the exact top-2 non-tritium benchtop experiments (`LiH/LiD` on `Mo-TZM` laser-flash $k$/$h_c$ and thermal-shock cycling) to run before hardware lock.

---

## Architecture & Quick Start (OrbStack ARM64)

```text
beam_driven_fusion/
├── constants.py        # AME2020 nuclear masses, CODATA constants, published IPR datasets
├── nuclear.py          # Bosch-Hale D-T/D-D, ICRU49/Ziegler stopping, relativistic kinematics, Kulsrud spin PDF
├── beam_source.py      # 3D MC deuteron transport -> 6D OpenMC FileSource HDF5 exporter
├── tit_kinetics.py     # Track 1A: Coupled TiT thermal conduction + D-implantation + dwell-weighted desorption
├── ipr_neutronics.py   # Track 1B: CadQuery IPR target head -> Gmsh DAGMC -> OpenMC 0.16 genuine R2S
├── gas_jet_cfd.py      # Track 2: OpenFOAM rhoPimpleFoam 2-way coupled supersonic T2 blooming + conservation checks
├── liquid_li_cfd.py    # Track 3: OpenFOAM interFoam (kOmegaSST) curved-backplate VOF + 1e-3 Pa evap vs boiling
├── ion_optics.py       # Track 4: Compiled JYFL IBSimu C++ ECRIS extraction + 87.5 mT B_z + EmittanceConv
├── medical_targets.py  # Track 5A: arXiv:2609.19166 compact medical targets (solid TiT vs polarized cryo T2 gas)
├── hybrid_bunker.py    # Track 5B: SHINE subcritical LEU Mo-99 tank + weight-windowed ICRP-116 bunker
├── plasma_bridge.py    # Underlying 2D (v, mu) Chang-Cooper Rosenbluth-Fokker-Planck engine (DFT 1971 verified)
├── flux_frontier.py    # Track 6: Maximum 14-MeV Neutron Flux Frontier + OpenMC JENDL-5 Spectrum Shootout
├── bca_zbl_kernel.cpp  # Compiled C++17 ZBL Binary-Collision Approximation (BCA) + full recoil cascades
├── bca_zbl.py          # Python wrapper + blind IPR (2 kW) & LLNL RTNS-II (60 kW) validation benchmarks
├── novel_*.py          # Novel Studies A-F & high-throughput lever synthesis
├── plotting.py         # Publication figures for all 6 tracks
└── cli.py              # Unified CLI across all tracks
```

```bash
# 1. Build the OpenFOAM CFD & JYFL IBSimu optics containers in OrbStack
#    (reuses marathon-neutronics:latest and read-only /nuclear-data mount)
docker build -f docker/Dockerfile.cfd -t beam-fusion-cfd:latest .
docker build -f docker/Dockerfile.optics -t beam-fusion-optics:latest .

# 2. Run physics & audit-regression verification tests (11 tests)
./run_neutronics.sh python -m pytest -v tests/

# 3. Reproduce the entire 6-track SOTA suite and all 6 figures
./scripts/run_sota_suite.sh
```

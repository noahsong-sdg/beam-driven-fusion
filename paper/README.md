# Landmark Paper II — Universal Physics & Techno-Economic Phase Diagram of 14-MeV D–T Transmutation

Replication package for *"The Universal Physics and Techno-Economic Phase Diagram of 14-MeV D–T Transmutation: From Solid Targets and Supersonic Gas Jets to Sub-Breakeven 20 T HTS Mirrors"*.

## Contents
- `manuscript_paper2_fed.md` — Markdown source manuscript.
- `latex/` — Self-contained `revtex4-2` LaTeX source (`paper2_universal_dt_phase_diagram.tex`), `references.bib`, compiled PDF (`paper2_universal_dt_phase_diagram.pdf`), vector figures (`figures/fig1..5.pdf`), and clean arXiv tarball (`paper2_arxiv.tar.gz`).
- `paper2_landmark_extensions.json` — Verified outputs for Extensions 2A–2D (RTNS-II/IPR lifetime calibration, exact relativistic 8-band $^{230}\mathrm{Th}$ transport, weight-window-converged `ICRP-116 AP` 4-step Bateman $^{226}\mathrm{Ra}(n,3n)\!\to\!{}^{208}\mathrm{Tl}$ Pb UQ with concentric 1.25 cm shells, and $\pm 12\%$ CAB stopping sensitivity).
- `mirror_vns_closed_and_master_matrix.json` — Verified outputs for the self-consistent 0D GDT/WHAM $20\ \mathrm{T}$ HTS Mirror VNS, oblique $45^\circ$ 8-duct coupled OpenMC medical blanket + 1-yr `CF4` $\mathrm{ThO_2}$ burnup + flux-volume-corrected 100-yr REBCO 3D coupon R2S, and complete 5-pathway parametric clinical master matrix.
- `novel_studies_report.json` — Local copy of Study F solid-target / Sobol / 7-case $^{226}\mathrm{Ra}$ shootout / gas-jet archive (canonical physics source code lives in peer repository `beam-driven-fusion/`).
- `generate_figures.py` — Standalone figure generator reproducing Figures 1–5 from local JSONs.

## Reproduction
```bash
# Run physics & OpenMC suites from peer repository beam-driven-fusion/
pytest -q ../../beam-driven-fusion/tests/test_study_f_lit_frontier.py

# Regenerate Figures 1-5 & compile PDF
python3 generate_figures.py
(cd latex && tectonic paper2_universal_dt_phase_diagram.tex)
```

# ICCV Two-Column LaTeX Manuscript Package (`CS²-TF`)

This directory contains the self-contained, double-blind two-column LaTeX source package for:
> **Canonical Second-Order Sufficiency for Continual Multimodal Learning under Zero-Support Structural Missingness**

## Contents
- `main.tex` — Complete 2-column ICCV manuscript (Abstract, Sections 1–5, Theorems 1–2, Proposition 3, Corollary 1, Equations 1–6, Figures 1–3, Tables 1–5).
- `iccv_review.sty` — CVF/ICCV-compatible two-column double-blind review style (`6.875 in × 8.875 in`, review line numbers, anonymous Paper ID header).
- `references.bib` — Complete BibTeX database (19 verified entries).
- `figures/fig1_positivity_cliff.pdf` — Vector PDF (`CLIP-B/16` & `CLIP-L/14` positivity-violation cliff, `ρ ∈ [0, 1]`).
- `figures/fig2_ablation_ladder.pdf` — Vector PDF (`60`-cell `CLIP-B/16` mechanistic ablation + `ZS-Uni`/`bECE`).
- `figures/fig3_closed_loop_pathology.pdf` — Vector PDF (Closed-loop `CS²-CL` pathology + Corollary 1 `DMD` rescue).

## Compiling on Overleaf (Recommended — 1 Click)
1. Upload `ICCV_CS2_TF_OVERLEAF_PACKAGE.zip` directly to Overleaf (**New Project → Upload Project**).
2. Set compiler to `pdfLaTeX` with main document `main.tex` and click **Recompile**.

## Switching to the Official CVF/ICCV Author Kit Style
Before final portal submission, download the target year's official CVF/ICCV author kit (`iccv.sty` and `ieeenat_fullname.bst`) from the conference website, place them beside `main.tex`, and update two lines in `main.tex`:
- Replace `\usepackage{iccv_review}` with `\usepackage[review]{iccv}`
- Replace `\bibliographystyle{plain}` with `\bibliographystyle{ieeenat_fullname}`

## Regenerating Figures from Source
From the repository root:
```bash
python scripts/generate_iccv_paper_figures.py --pdf-dir paper_iccv/figures
```

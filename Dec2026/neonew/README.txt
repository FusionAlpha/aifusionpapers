A fast multifidelity moment solver for multispecies neoclassical transport
FusionAlpha

The manuscript, figures and experiment sources form one directory. Keep the
relative paths when moving the files. Run the commands below from this folder.

1. Read or build the article
   Open multifidelity-neo-2026.pdf, or build main.tex with a TeX installation
   that includes elsarticle, siunitx and the other packages in the preamble.

       latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

   The bibliography is in main.tex. The seven vector figures are included
   under reproduction/results/. Building main.pdf requires no numerical runs.

2. Redraw the figures from the included data
   Use Python 3.10 or later, NumPy and Matplotlib.

       python3 reproduction/redraw.py

   The script calls the original functions in reproduction/figures.py and
   writes copies to redrawn/. It leaves the original PDFs intact. Figures 1
   and 2 use analytic expressions and matrix structure. Figures 3 through 7
   use the CSV data in reproduction/plot-data/.

   Figure 1   pitch-weights.pdf          Pitch-angle weights
   Figure 2   structure.pdf              Schur elimination
   Figure 3   signs.pdf                  Signs of weak transport signals
   Figure 4   profiles.pdf               Signed radial profiles
   Figure 5   convergence.pdf            Order dependence of the errors
   Figure 6   rotation-response.pdf      DIII-D momentum and parallel current
   Figure 7   rotation-resolution.pdf    DIII-D carbon flux and energy basis

   The nonrotating data retain the original transport values and omit the
   earlier run's timing columns. table-2-times.csv gives the unrounded median
   times used in the manuscript for NEO and orders 5 and 17, in milliseconds
   per nine-surface profile. summary.csv contains errors and sign counts.
   rotation.csv and rotation-summary.csv cover the five DIII-D surfaces.

3. Recompute from physical inputs
   See reproduction/REPRODUCE.txt for the compiler, libraries and external
   GACODE revision. Use a fresh output directory for each calculation.

       mkdir computed
       cd computed
       bash ../reproduction/run.sh /absolute/path/to/gacode

   This run generates new timings and calls figures.py automatically. Use
   figures.py directly only with these freshly computed CSV files. The public
   reg19 input comes from the external GACODE source tree. Attribution and
   license notices are in reproduction/NOTICES.txt.

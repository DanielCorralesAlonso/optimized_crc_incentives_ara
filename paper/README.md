# Paper

`main.tex` is the manuscript, in the submission format of the European Journal of
Operational Research (Elsevier's `elsarticle` class; single column, 11pt, 1.5 line
spacing; APA references with `apacite`). Its figures are read from `figures/`, which
`collect_figures.sh` fills from the pipeline's `outputs/`:

    bash run_paper.sh                 # from the repo root: every run the paper uses
    bash paper/collect_figures.sh     # copy the figures the paper includes
    cd paper && latexmk -pdf main.tex

The bibliography is `sample.bib`. `elsarticle.cls`, `apacite.sty` and `apacite.bst`
are kept here so the paper builds where they are not installed (Overleaf has them).

For the submission system, which wants each figure as a separate file:

    cd paper && python export_figures.py   # ejor_figures/Figure_<n>[a|b].pdf

The cover letter is `cover_letter.tex`, the highlights `highlights.txt`.
LaTeX build files are ignored by git.

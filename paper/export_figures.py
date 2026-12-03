"""
Write one file per figure of main.tex for the journal's submission system:

    cd paper && python export_figures.py

gives ejor_figures/Figure_<n>[a|b].pdf in the order of the text; a figure with panels
(subfigures) gives one file per panel. TikZ diagrams are built on their own pages with
the preamble of main.tex and cropped; charts are copied from figures/ (vector PDFs,
written by the plotting scripts and collected by collect_figures.sh).
"""
import os
import re
import shutil
import subprocess

OUT = "ejor_figures"

s = open("main.tex").read()
pre, body = s.split(r"\begin{document}", 1)
figs = re.findall(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", body, flags=re.S)
os.makedirs(OUT, exist_ok=True)

tikz, names = [], []
for n, f in enumerate(figs, 1):
    panels = re.findall(r"\\begin\{subfigure\}.*?\\end\{subfigure\}", f, flags=re.S) or [f]
    for p, pan in zip("ab" if len(panels) > 1 else [""], panels):
        name = f"Figure_{n}{p}"
        pic = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", pan, flags=re.S)
        if pic:
            tikz.append(pic.group(0))
            names.append(name)
        else:
            g = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", pan).group(1)
            shutil.copy(os.path.join("figures", g), os.path.join(OUT, name + os.path.splitext(g)[1]))
            print(f"  {name}: {g}")

if tikz:
    doc = pre + "\\pagestyle{empty}\n\\begin{document}\n" + "\n\\newpage\n".join(tikz) + "\n\\end{document}\n"
    open(os.path.join(OUT, "_tikz.tex"), "w").write(doc)
    env = dict(os.environ, TEXINPUTS=os.path.abspath(".") + "//:")  # elsarticle.cls, apacite.sty
    run = lambda *c: subprocess.run(c, cwd=OUT, env=env, check=True, stdout=subprocess.DEVNULL)
    run("pdflatex", "-interaction=nonstopmode", "-halt-on-error", "_tikz.tex")
    run("pdfcrop", "_tikz.pdf", "_tikz_crop.pdf")
    run("pdfseparate", "_tikz_crop.pdf", "_page%d.pdf")
    for k, name in enumerate(names, 1):
        os.replace(os.path.join(OUT, f"_page{k}.pdf"), os.path.join(OUT, name + ".pdf"))
        print(f"  {name}: TikZ diagram")
    for f in os.listdir(OUT):
        if f.startswith("_"):
            os.remove(os.path.join(OUT, f))

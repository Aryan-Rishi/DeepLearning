# Report (LaTeX, Overleaf-ready)

- Format (Moodle, COMP0220 Coursework section): **15-page report using the ACM template**, delivered with the GitHub repo. Due 16:00 UK, 22/12/2026. `main.tex` uses `acmart` (`sigconf,nonacm`) and currently compiles to 12 pages.
- Live copy: Overleaf project `DeepLearningCrisisMMD` (https://www.overleaf.com/project/6b1aa2a46d0a64dd50bbc98a). Edit there; keep this folder in sync if the repo copy should match.

- `main.tex` holds the whole report: text, tables and the bibliography (`thebibliography`). Figures are in `figures/`.
- **Overleaf:** zip this `report/` folder, then New Project → Upload Project. Compiler: pdfLaTeX (the default). Compile twice to resolve references.
- Blue text is draft prose for the group to review and rewrite. Set `\showdraftfalse` in the preamble to print everything in black.
- Every number comes from `../results/`. To refresh a figure after re-running the pipeline, copy it again from `results/` (the file names map one to one: `env_fig*` ← `results/environment/figures/`, `a_*`/`b_*` ← `results/{figures,confusion,curves}/`, `c_*` ← `results/partC/figures/`).

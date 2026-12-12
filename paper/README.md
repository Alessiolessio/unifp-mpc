# MPPFC graduation monograph

Open this folder as the VS Code workspace. The entry point is `main.tex`. Edit personal and administrative details in `metadata.tex`. Chapter source files, preliminary material and appendices are separate. Literature citations use keys from `references.bib`. Figures are included locally as TikZ, PDF, PNG or JPEG. Chapter 3 opens with the author’s [system overview](figures/mppfc_overview.png). Section 3.2 follows the [detailed planning cycle](figures/mppfc_pastel_tone.png).

## Compile and read

On the writing machine run

```bash
cd /home/nexus/unifp-mpc/paper
./compile
code .
```

The PDF is `/home/nexus/unifp-mpc/paper/build/main.pdf`. The script selects the project-local TeX Live if present and otherwise uses the TeX distribution on PATH. Latexmk runs pdfLaTeX and BibTeX and repeats passes as needed. Network access, Biber, an SVG converter and shell escape are unnecessary for a build. The equivalent direct command with the installed local distribution is

```bash
cd /home/nexus/unifp-mpc/paper
export PATH="$PWD/.texlive/bin/x86_64-linux:$PATH"
latexmk -pdf -synctex=1 -interaction=nonstopmode -halt-on-error main.tex
```

The project settings enable automatic compilation after changes to watched source files. Save an edit and follow the LaTeX Workshop output channel. With a TeX source active, Ctrl+Alt+B explicitly builds the project. Ctrl+Alt+V opens the integrated PDF preview. The command palette also offers **LaTeX Workshop: View LaTeX PDF file**. Move the PDF editor into the right editor group via **View: Move Editor into Next Group** if needed. Ctrl+Alt+J in a source takes the preview to the current line. Ctrl+click in the PDF returns to the corresponding TeX source. Included TeX files identify the root manuscript in their first line.

```bash
./compile -c       # remove auxiliary files, retain the PDF
./compile -gg      # clean and regenerate the PDF and all dependencies
```

## Environment

This workspace has a project-local x86-64 TinyTeX distribution (TeX Live 2026). The tested engines are pdfTeX 1.40.29, XeTeX 0.999998 and LuaHBTeX 1.24. The manuscript uses pdfTeX with Latexmk 4.90 and BibTeX 0.99e. Biber is absent. Ubuntu 22.04 supplies Poppler 22.02.0. VS Code 1.126.0 and LaTeX Workshop 10.20.1 were verified. The extension settings here apply when this folder is opened. The local TeX installation and private reference materials are ignored by Git. A fresh Ubuntu checkout can instead use the distribution packages once, with administrator access for apt:

```bash
sudo apt update
sudo apt install texlive-full latexmk poppler-utils
code --install-extension james-yu.latex-workshop
```

A preinstalled TeX Live with pdfLaTeX, BibTeX, abnTeX2/memoir, TikZ, Portuguese and English language support and the packages in `preamble.tex` can be used directly. On a machine using system TeX, set the workspace setting `latex-workshop.synctex.path` to `synctex`. On this machine it points from the PDF directory to the installed local binary. Neither the thesis archives nor the publication PDFs are inputs to the manuscript build.

## Editorial records

Read [writing rules](AGENTS.md), [chapter outline and style](writing_notes/style_guide.md), [institutional requirements and the AI declaration](writing_notes/institutional.md), [source ledger](writing_notes/references.md), [claim map](writing_notes/claim_map.md), [figure inventory](writing_notes/figures.md) and [draft status and review](writing_notes/status.md). The experimental archive remains under the repository's `docs/` directory.

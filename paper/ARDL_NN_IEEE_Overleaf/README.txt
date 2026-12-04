ARDL-guided neural forecasting: IEEE Overleaf project

Root document: main.tex
Compiler: pdfLaTeX on Overleaf (standard IEEEtran conference class).
Local verification: compiled with Tectonic 0.17.0 and BibTeX.
The PDF was visually inspected. No unresolved citations, cross-references,
missing inputs, or overfull boxes were found in the final build.
Bibliography: references.bib, IEEEtran BibTeX style.
Dependencies: fontenc (T1), amsmath, amssymb, booktabs, graphicx, url, cite,
algorithmic. These are standard TeX Live packages.

The manuscript reports three datasets: CPI inflation, housing-start growth,
and unemployment. All result tables and the cross-dataset figure use this
scope. GRU is excluded from the manuscript results.
Original experiment files and model implementations remain unchanged.

All included tables/*.tex files and the three referenced PDF figures are
required. The tables/*.csv files in the working directory preserve exact
values and their source runs; they are evidence files, not LaTeX inputs.
The upload ZIP contains only typesetting dependencies and this README.

Evidence sources and model/configuration mapping:
  tables/evidence_sources.csv
  tables/selected_results.csv
  tables/alternative_baselines.csv
  tables/dataset_protocol.csv

Rebuild publication assets from the repository root:
  MPLCONFIGDIR=/tmp/mpl-paper /usr/bin/python3.11 paper/build_multidataset_assets.py
This command reads saved forecasts and metrics and does not fit models.

The main tables use validation-selected configurations. Configuration-grid
averages and best-observed test results are identified separately in the text.
Author and affiliation fields remain anonymous because verified submission
metadata has not been supplied.

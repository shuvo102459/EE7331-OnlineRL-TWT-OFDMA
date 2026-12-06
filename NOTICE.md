# Copyright and licensing

## Who holds the copyright

Copyright © 2026 Ahmed Selim Anwar, Ahmed Maksud, Joarder Jafor Sadique,
Charles Wiame, and Marcelo Menezes De Carvalho — Department of Electrical
Engineering, Ingram School of Engineering, Texas State University, San Marcos,
TX, USA.

## Two licences, because there are two kinds of thing here

**The code is GPL-2.0-only.** `SPDX-License-Identifier: GPL-2.0-only`. The full
text is in [LICENSE](LICENSE).

This is not an arbitrary pick. The simulator in this repository includes ns-3
headers and links ns-3 libraries, and ns-3 is distributed under GPL-2.0. A
combined work has to be distributable under those terms, so the code here is
offered under the same licence rather than one that would conflict with it. The
`LICENSE` file is ns-3's own copy of the GPL-2.0 text, byte-for-byte, so there
is no question of which version is meant.

Covered by this: everything under `1-environment/`, `2-training/`,
`3-evaluation/`, `4-experiments/`, `5-analysis/`, `6-verification/`, plus
`run_all.sh`, `CMakeLists.txt` and `twt-ofdma-online-simulation.cc`.

**The written material and the data are CC BY 4.0.**
`SPDX-License-Identifier: CC-BY-4.0`, the full terms being at
<https://creativecommons.org/licenses/by/4.0/legalcode>.

Covered by this: the report and its sources under `report/`, the figures under
`figures/`, the results under `results/`, the frozen experiment output under
`run-data/`, and the markdown documentation.

A copyleft code licence on a PDF and a pile of measurement JSON would not mean
much. What those need is attribution, which is what CC BY asks for.

## Reusing it

Use the code under the GPL-2.0. Reuse a figure, a table or a number with a
citation to the report in [`report/`](report/).

## Third-party components, and what was not copied

- **ns-3.44 and ns3-ai** are dependencies, not included here. They remain under
  their own licences.
- **Stable-Baselines3, Gymnasium, PyTorch, NumPy, SciPy, pandas and
  matplotlib** are dependencies installed from PyPI, each under its own
  licence. `requirements.txt` pins the versions used.
- **The offline half of the comparison** — the dataset, the five offline
  policies and the hand-designed controller — comes from our group's earlier
  study, [802.11ax-OfflineRL-TWT-OFDMA](https://github.com/shuvo102459/802.11ax-OfflineRL-TWT-OFDMA).
  This repository reuses its simulator and its evaluation routine unchanged,
  which is what makes the two halves comparable.
- **A labmate's related work on 802.11ax TWT scheduling** informed the
  environment-wrapper structure and the Stable-Baselines3 hyperparameter shape,
  reused with permission. No files were copied from it and none of its data:
  its MDP is incompatible with this one. That work is GPL-2.0-only, which this
  repository's code licence is in any case compatible with.
- **`1-environment/vendor/`** holds files taken unchanged from our own offline
  project, kept in a separate folder precisely so it is obvious which code was
  written for this study and which was inherited.

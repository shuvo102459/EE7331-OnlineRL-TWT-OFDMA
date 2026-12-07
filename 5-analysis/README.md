# Analysis

Analysis reduces saved episode measurements to tables and figures. The packaged results are enough for the archived-data checks and comparison tables.

[`build_comparison.py`](build_comparison.py) reduces the original per-world
measurements to `comparison_17.json`.
[`emit_table.py`](emit_table.py) reads that summary to produce Markdown, CSV,
and LaTeX tables. [`run_comparison.sh`](run_comparison.sh) can rebuild the
tables from the packaged summary. Raw reduction and redrawing figures need
the inputs described in [the reproduction guide](../README-reproduce.md).

See the [code guide](../CODE-GUIDE.md) for each file’s connections and expected result.

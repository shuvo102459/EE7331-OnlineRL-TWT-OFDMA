# Verification

These checks cover imports, training and evaluation consistency, and the values reported in the paper. Some gates require the original datasets or a working simulator.

Start with [`report/verify.sh`](../report/verify.sh) to check predefined
numeric values against the archived results. [`gate0_imports.py`](gate0_imports.py)
checks the Python import paths. The reward, environment, and budget gates
test the original runtime when their inputs are available. A reported skip
indicates that a gate's input or dependency was missing.

See the [code guide](../CODE-GUIDE.md) for each file’s connections and expected result.

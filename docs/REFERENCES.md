# Software and model references

- [nmrglue](https://www.nmrglue.com/): Bruker reading and FID processing.
- [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/): numerical arrays, optimization, integration, and signal processing.
- [lmfit](https://lmfit.github.io/lmfit-py/): constrained peak fitting.
- [pybaselines](https://pybaselines.readthedocs.io/): baseline algorithms.
- [Dash](https://dash.plotly.com/) and [Plotly](https://plotly.com/python/): local user interface and spectrum plots.
- [openpyxl](https://openpyxl.readthedocs.io/): Excel export.

Exact versions are specified in `pyproject.toml`; `requirements-lock.txt` also pins transitive dependencies used by the installer. Each dependency retains its own license.

Published model sources, reference chemical identities, parameter units, and application-specific search bounds are recorded in `nmr_app/models/target_models_700MHz.json`. This file distinguishes literature parameters from fitting assumptions. Configuration provenance does not itself validate a measured compound identity or concentration.

The project license has not yet been selected by the lab.

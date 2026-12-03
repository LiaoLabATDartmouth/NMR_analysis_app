# Optional calibration metadata

Viewing a spectrum and using an ethanol equation require no metadata file. For a calibration, place `metadata.csv` in the folder that you browse to. Keep just these three columns:

| Column | Meaning | Example |
| --- | --- | --- |
| `acquisition_path` | Relative path from this CSV to the folder containing `fid` and `acqus` | `standard_01/10` |
| `standard_analyte` | `ethanol` or `ammonium` | `ethanol` |
| `standard_concentration_mM` | Known concentration in the final NMR tube, in mM | `0.1` |

```csv
acquisition_path,standard_analyte,standard_concentration_mM
standard_01/10,ethanol,0.1
standard_02/10,ethanol,0.2
standard_03/10,ethanol,0.3
```

The path must identify an acquisition inside the metadata folder. Do not infer concentrations from filenames. Standards need at least three distinct concentrations and acceptable peak measurements to build a calibration. Browse the standards folder to register them before using **Build calibration from study standards**. Use standards from the same experiment and preparation conditions as the samples; matching processing settings alone does not establish chemical comparability.

CSV files can be edited in a spreadsheet application and saved as UTF-8 CSV. Ordinary samples do not need a row. If you change metadata while the app is open, restart it before building a new calibration.

The app also supports the original lab study's complete five-file inventory under `data/` (`metadata.csv`, `batches.csv`, `experiments.csv`, `acquisition_parameters.csv`, and `study_settings.json`). A partial inventory reports an error. This advanced format is not necessary for ordinary folder browsing.

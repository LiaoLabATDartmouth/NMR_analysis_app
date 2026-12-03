# Liao lab 1H NMR data analysis app

A local browser app for reviewing Bruker 1D proton NMR spectra, adjusting phase, finding target peaks, measuring areas, and calculating ethanol or ammonium concentrations. Spectra stay on your computer. No account or cloud service is required to analyze data.

## Install on macOS

Supported installation: **macOS 14 or newer**, Apple Silicon or Intel, with **Python 3.12 or 3.13**. Python 3.12 is recommended. The app opens in Safari, Chrome, or another current browser.

1. Install Python 3.12 from [python.org](https://www.python.org/downloads/macos/) if it is not already installed. The installer needs an internet connection to download the Python packages.
2. On this repository, choose **Code → Download ZIP**. Extract it to a normal writable folder, for example `Documents/NMR_analysis_app`. Keep the full folder together.
3. Double-click **Install NMR App.command**. It creates a private `.venv` environment inside the app folder and installs the required packages. It does not change your system Python packages.
4. After installation finishes, double-click **Launch NMR App.command**. Your browser opens at `http://127.0.0.1:8050`.

Keep the Terminal window open while using the app. Press **Control-C** in that window to stop it. The installation is required only once, and again after updating the app. Launching an installed app does not need an internet connection.

If macOS asks whether to open a downloaded script, use Finder's **Open** action or Privacy & Security to approve that specific script after reviewing its contents. If the download lost executable permissions, open Terminal in the app folder and run:

```sh
bash "Install NMR App.command"
bash "Launch NMR App.command"
```

Python installed elsewhere can be used explicitly:

```sh
/path/to/python3.12 setup_env.py
bash "Launch NMR App.command"
```

## Try the six included ethanol samples

The `examples/ethanol` folder contains the original Bruker acquisition and spectrum files needed to load the **0.1, 0.2, 0.3, 0.4, 0.5, and 0.6 mM** ethanol standards. These are real experimental examples, not certified concentration reference materials. Their preparation and acquisition limitations are described in [examples/README.md](examples/README.md).

1. In **1. Load samples**, browse to `examples/ethanol`, select the samples, and click **Load samples**. No samples are selected automatically.
2. Apply a phase correction in **2. Phase correction**. Trying another method replaces the applied correction and retains comparison scores.
3. Select peaks and click **Search targets** in **3. Find target compounds**.
4. Choose baseline and area methods, review **Fit acceptance thresholds**, then click **Correct baseline & measure areas**.
5. In **5. Quantification**, use **Add rules** for each peak you want quantified. For an ethanol proton-ratio equation, enter the reference concentration **in the final NMR tube**, in mM. CH₃ and CH₂ use 3 and 2 protons respectively. Ammonium requires a calibration built from explicitly labeled standards.
6. Calculate concentration, review the plots and acceptance messages, then export CSV, Excel, or TSV in **6. Export results**.

The nominal reference concentration recorded for the historical example preparation is **0.0397 mM**. It is not entered automatically: its chemical identity and stock preparation have not been independently verified. Using that number demonstrates the workflow; it does not certify the returned ethanol concentrations.

## Load your own data

Browse to a Bruker acquisition folder containing `fid` and `acqus`, or to a nearby parent folder containing sample folders and experiment numbers. Keep the Bruker folder structure intact. Discovery is limited to the selected folder and two levels beneath it; open a deeper folder if needed. Each acquisition has a distinct path-based identity, including samples with matching names from different directories.

Raw FID processing is used by the review app. `pdata/1/1r`, `1i`, and `procs` are retained in the examples for processed-spectrum compatibility. Only **1D proton** acquisitions are supported. Hidden folders, symbolic links, and folders named `backup` are excluded from browsing. Source spectra are read without modification. Acquisitions with recorded ADC overflow are excluded and reported in the loading panel.

Ordinary sample viewing and ethanol equations do not require a metadata table. Reference concentration is entered explicitly when adding a rule. For calibration standards, see the concise [metadata format](docs/METADATA.md). Concentrations are reported for the final NMR tube; the app does not invent dilution corrections when preparation volumes are unavailable.

## Interpretation

The configured targets are ethanol, ammonium, TSP-d₄, non-deuterated TSP, and DSS. Models were configured for the lab's nominal 700 MHz experiments; actual acquisition frequency is read from Bruker parameters. Some signals, including the non-deuterated TSP sidechain, do not have an enabled fitting configuration. The app identifies that limitation rather than inventing a splitting model. Finding a signal in a diagnostic region does not establish compound identity.

Fit acceptance thresholds assess model behavior, not absolute concentration accuracy. Poor phase, water-suppression effects, overlap, reference preparation, and relaxation can still bias results. Review measured peaks, blanks, and calibration recoveries before interpreting experimental differences. Receiver-gain normalization affects display scaling; within-spectrum area ratios and calculated concentrations are unchanged.

## Troubleshooting and maintenance

- **Python not found:** install Python 3.12, then rerun the installer. The system Python supplied with an older macOS is insufficient.
- **No samples listed:** open the acquisition folder or a closer parent. A supported raw acquisition needs `fid` and `acqus` and must be 1D proton data.
- **Port 8050 is in use:** stop the other app, or run `bash "Launch NMR App.command" --port 8051`.
- **Missing packages or after updating:** rerun **Install NMR App.command**. If you move the app folder after installing it, move or rename its existing `.venv` first, then rerun the installer at the new location. Virtual environments are not portable folders.
- **Installing fails:** keep the Terminal error message. Confirm internet access and the supported Python/macOS versions. Do not install packages using `sudo`.

For development and tests:

```sh
python3.12 setup_env.py --dev
.venv/bin/python -m pytest -q
.venv/bin/python -I -m nmr_app --root . --no-browser
```

The test suite includes synthetic spectra with known truth, installed-package startup checks, and checks of the six example acquisitions. GitHub Actions runs on Apple Silicon and Intel macOS with Python 3.12 and 3.13. See [scientific and software references](docs/REFERENCES.md) for dependencies and model provenance.

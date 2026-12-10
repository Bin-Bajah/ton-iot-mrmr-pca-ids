# Installation guide (Windows 10/11)

**You need:** about 2 GB free disk space, an internet connection for the first setup, and Python 3.11.

## 1. Install Python 3.11 (one time)
1. Download Python 3.11.9 from https://www.python.org/downloads/release/python-3119/ (Windows installer, 64-bit).
2. Run it and tick **"Add python.exe to PATH"** on the first screen, then click Install Now.

## 2. Get the project
Open https://github.com/Bin-Bajah/ton-iot-mrmr-pca-ids, click **Code > Download ZIP**, then right-click the ZIP and choose **Extract All**. Put the folder somewhere simple, for example `C:\ton-iot`. Avoid synced folders such as OneDrive.

## 3. Install (one time, about 5 to 15 minutes)
Double-click **setup.bat**. It creates a private Python environment and installs the pinned packages (including a CPU-only PyTorch, about 200 MB). Wait for "Setup complete".

## 4. Start the dashboard
Double-click **run_dashboard.bat**. A window opens and your browser shows the dashboard at http://localhost:8501. Keep the window open while you use it; close it to stop.

## 5. Try it
- Pages 1 to 6 and 7 to 9 read the saved results, so they work immediately.
- On **New Traffic Prediction**, choose binary or multiclass and upload `sample_data/sample_traffic.csv`, or any raw ToN-IoT network CSV.
- **Results Export** downloads all tables, charts and statistics as a ZIP.

## Troubleshooting
- "Python 3.11 is required": install it as in step 1 and run setup.bat again. Make sure PATH was ticked.
- Windows SmartScreen warns about the .bat file: click More info, then Run anyway.
- The browser does not open: open http://localhost:8501 yourself.
- Port busy: close other dashboard windows, or run `venv\Scripts\python.exe -m streamlit run app.py --server.port 8502`.
- Setup fails during download: check the connection and run setup.bat again; it resumes.

## Re-running experiments (optional)
Not needed to use the dashboard. See README.md; full runs take hours.

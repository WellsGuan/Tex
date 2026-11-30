# Input data

`DEXUSUK.csv` is an unchanged CSV downloaded from FRED on 2026-11-30.

- Series: https://fred.stlouisfed.org/series/DEXUSUK
- Download: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSUK
- Provider: Board of Governors of the Federal Reserve System (US), via FRED.
- Unit: U.S. dollars per one U.K. pound sterling.
- Frequency/convention: daily noon buying rate in New York.
- Columns: `observation_date`, `DEXUSUK`.
- Missing quotes remain as empty fields in the raw export.
- Row counts, date range and SHA-256 are recorded in `DEXUSUK_metadata.json`.

Use `python code/main.py --task data` from the project directory to generate a separate returns CSV under `results/`. Raw prices are never overwritten.

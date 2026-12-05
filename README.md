# Smart Traffic Management (Project C)

Individual Machine Learning course project. One simulated four-way intersection in SUMO, comparing a fixed-time baseline, GA-optimized fixed plans, a GP-evolved adaptive rule and a stacked next-hour traffic volume predictor.

Status: setup only. Implementation has not started.

- Design: `docs/superpowers/specs/2026-12-05-smart-traffic-design.md`
- Plan: `docs/superpowers/plans/2026-12-05-smart-traffic-implementation.md`

## Setup

The project uses the shared environment `C:\envs\ml`.

```powershell
C:\envs\ml\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
C:\envs\ml\Scripts\python.exe -m pip install --no-deps -e .
```

SUMO comes from the `eclipse-sumo` package, so no separate installer is needed. Importing `traffic` sets `SUMO_HOME`.

```powershell
C:\envs\ml\Scripts\sumo.exe --version
```

## Data

UCI Metro Interstate Traffic Volume (Hogue, DOI [10.24432/C5X60B](https://doi.org/10.24432/C5X60B), CC BY 4.0). The data is not committed. Download <https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip> and extract the CSV to `data/raw/Metro_Interstate_Traffic_Volume.csv`.

## Tests

```powershell
C:\envs\ml\Scripts\python.exe -m pytest
```

## Layout

```
config/    settings file
data/      dataset (not committed)
sim/       generated network and scenario files
src/       the `traffic` package
scripts/   one entry point per experiment
tests/     unit and SUMO integration tests
results/   CSV files, plots, saved models (not committed)
report/    report and discussion notes
```

# Effects of Improving Physical Activity and Sleep on Later Cognition

Code for a STATS 420 (Causal Inference, Fall 2026) course project using AABC/HCP-Aging
Release 2 non-imaging data. The project estimates the effect of improving physical activity,
with the change in sleep held fixed, on later fluid cognition and memory. It also estimates
the effect of improving sleep with the change in activity held fixed.

- **Exposures** (change between the first two visits with cognitive scores, t0 → t1):
  - `A = 1` if weekly MET-minutes (IPAQ, cleaned) increased by at least 600
  - `S = 1` if the PSQI global score decreased by at least 3 points
- **Outcomes:** `FluidIQ_Tr35_60y` and `Memory_Tr35_60y` at t1
- **Identification:** back-door adjustment for baseline confounders, with the two
  exposures treated as a joint intervention
- **Estimation:** OLS, IPW, outcome regression, AIPW and cross-fitted AIPW (primary),
  with XGBoost nuisance models; causal forest for exploratory heterogeneity
- **Sensitivity:** robustness values and benchmarking against observed confounders

## Repository contents

| File | Purpose |
|---|---|
| `aabc_eda.py` | Data cleaning, exploratory analysis, and construction of the analysis frame |
| `aabc_estimation.py` | Positivity checks and trimming, effect estimation, sensitivity analysis, heterogeneity, fold-split stability, and the report figure |
| `requirements.txt` | Python packages |

## Data

The data are **not included** in this repository. AABC Release 2 data are distributed under
the AABC Data Use Terms and require registration to access. See the
[AABC Release 2 page on BALSA](https://balsa.wustl.edu/) for access.

The scripts expect the non-imaging file `AABC_Release2_Non-imaging_Data-XL.csv`. Column
names are on the second row of that file, and the scripts handle this. Before running, set
the file locations at the top of each script:

- `aabc_eda.py`: `DATA`, the path to the CSV file
- `aabc_estimation.py`: `FRAME`, the path to `eda_output/analysis_frame.csv`, created by the
  first script

## Setup

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

On macOS, XGBoost also needs the OpenMP runtime:

```bash
brew install libomp
```

## Running the analysis

Run the scripts in order:

```bash
python aabc_eda.py
python aabc_estimation.py
```

`aabc_estimation.py` takes over an hour, mostly because of the fold-split stability check
(40 cross-fitted AIPW fits). Set `RUN_STABILITY = False` near the top of the script to skip
it, or `RUN_FOREST = False` to skip the causal forest.

## Outputs

`aabc_eda.py` writes to `eda_output/`:

- `cleaning_record.csv`: each cleaning rule and the number of values it changed
- `availability_by_event.csv`, `descriptives.csv`, `within_between_variation.csv` (ICCs)
- `figures/`: availability heatmap, histograms, trajectories, baseline correlations,
  activity-change plots, baseline overlap by group
- `analysis_frame.csv`: one row per participant, with t0 and t1 values and exposures `A` and `S`

`aabc_estimation.py` writes to `eda_output/estimation_output/`:

- `estimates.csv`: all estimators for both effects and both outcomes
- `interaction_estimates.csv`: effects at each level of the other exposure, and the A × S interaction
- `robustness_values.csv`, `benchmarks.csv`: sensitivity analysis
- `stability_fold_splits.csv`: cross-fitted AIPW across 10 fold splits
- `propensity_overlap.png`, `forest_primary.png`: figures used in the report

These output folders contain participant-level data and are excluded from version control by
`.gitignore`.

## Acknowledgments

I thank Dr. Dara Ghahremani (UCLA Department of Psychiatry & Biobehavioral Sciences and Semel Insitute for Neuroscience and Human Behavior) for generously sharing the AABC Release 2 data used in this project.

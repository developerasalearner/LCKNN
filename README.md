# LCKNN: locally credible nearest-neighbour weighting

Code, stored results and checks for the manuscript that evaluates
credibility- and overlap-based neighbour weighting in k-nearest-neighbour
classification (LCKNN-F and LCKNN-A) against six baselines on sixteen
datasets.

Everything in the paper, and the additional analyses, comes from one script.
A second script turns its output into the paper's tables and figures, and a
third checks every number the paper quotes.

| File | What it does |
|---|---|
| `lcknn_experiments.py` | Runs every experiment and writes a results folder |
| `make_paper_results.py` | Builds the paper's tables and figures from a results folder |
| `verify_results.py` | Checks a results folder against the numbers in the paper |
| `results/LCKNN_results_final/` | The stored results of the full run reported in the paper |
| `docs/PAPER_MAP.md` | Where each table and figure of the paper comes from |

## Quick start

Python 3.10 to 3.13 (3.12 recommended) on macOS or Linux. On Windows, use WSL or Git Bash, or
the plain Python commands further down.

```bash
./setup.sh            # builds .venv and fits LMNN and NCA as a self-test (a few minutes)
./run.sh verify       # checks the stored results against the paper (about a minute)
./run.sh smoke        # every stage on small data, in the background (a few minutes)
./run.sh full         # the full run, in the background (14 to 22 hours on a laptop)
```

`./run.sh verify` needs no downloads and no credentials. It rebuilds every
table and figure from `results/LCKNN_results_final/` into a temporary folder
and compares 52 numbers with the values printed in the paper. Every check
should pass.

While a background run is going:

```bash
./status.sh           # one snapshot
./status.sh -w        # live dashboard
./status.sh -f        # follow the log
./stop.sh             # stop; finished stages are kept and the next run resumes
```

When a run finishes, its folder `LCKNN_results_<timestamp>/` holds the
workbook, the prediction records, the figures and a `paper/` folder with the
paper's tables and figures. To check a full run of your own:

```bash
./run.sh verify LCKNN_results_<timestamp>
```

The numbers should agree with the stored results. Runtimes depend on the
machine and are reported, not checked. A smoke run uses one seed, three folds
and the eight built-in datasets, so only its structure is checked.

### Without the shell scripts

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # Windows: .venv\Scripts\python
.venv/bin/python verify_results.py
.venv/bin/python lcknn_experiments.py --smoke
.venv/bin/python lcknn_experiments.py --full
.venv/bin/python make_paper_results.py LCKNN_results_<timestamp>
```

## Datasets

| Source | Datasets | Needs |
|---|---|---|
| scikit-learn (built in or generated) | Breast Cancer, Digits, Moons, Circles, Synthetic-HighDim, Synthetic-Noisy, Synthetic-Distance, Synthetic-Overlap | nothing |
| UCI Machine Learning Repository | Heart Disease, Sonar, Ionosphere, Glass Identification | internet |
| Kaggle | Lung Cancer, Disease, Titanic, Diabetes | internet and a Kaggle API token |

Statlog (Vehicle Silhouettes) is also loaded in the full run and reported
separately as the excluded dataset.

The smoke run uses only the scikit-learn datasets. The full run needs all
sixteen. Before starting it:

```bash
python3 check_uci.py       # tries each UCI dataset by every route the pipeline uses
python3 check_kaggle.py    # loads the four Kaggle datasets exactly as the pipeline does
```

For Kaggle, create a token at kaggle.com, under Settings, API, Create New
Token, and put the downloaded file in place:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

## What the full run does

| Stage | Content |
|---|---|
| Core | 16 datasets, 5 seeds (42, 7, 2024, 1337, 99), 10-fold stratified cross-validation, clean data and Gaussian feature noise (sigma = 0.1, added after standardisation), protocols P1 and P2 |
| P3 | Distance-KNN and Kernel-KNN also tune their decay parameter (gamma in 0.05 to 2) by the same inner 3-fold cross-validation as k |
| Label corruption | 5, 10 and 20 per cent of training labels changed at random, 3 repetitions |
| Weight cap | capped (kappa = 3) against uncapped weights |
| Feature-noise sweep | sigma from 0 to 0.5 |
| Component ablation | all eight on/off combinations of credibility, overlap and distance |
| Sensitivity, scalability | accuracy at each fixed k; time against training-set size |
| Prediction records | every test prediction of seed 42 under P2, clean and with 20 per cent label corruption, with each neighbour's distance, credibility, overlap and weight |

The three protocols:

- **P1** baselines at library defaults (k = 5); LCKNN searches k.
- **P2** every method searches k in {3, 5, 7, 9, 11, 15, 21} by inner 3-fold cross-validation.
- **P3** as P2, and Distance-KNN and Kernel-KNN also search gamma.

Each stage is checkpointed in `_checkpoints_<mode>/`, so an interrupted run
resumes after the last finished stage.

## Environment

`requirements.txt` pins scikit-learn 1.7.2 and metric-learn 0.7.0, the
versions that produced the stored results; metric-learn supplies LMNN and
NCA. `setup.sh` records the resolved versions in `docs/ENVIRONMENT.txt`.

## Layout of a results folder

```
LCKNN_results_<timestamp>/
  LCKNN_Results.xlsx        every fold-level record and every test (73 sheets; README sheet first)
  prediction_records/       records_per_prediction.csv.gz, records_neighbours.csv.gz
  figures/                  diagnostic figures written by the pipeline
  latex_tables/             P2 tables written by the pipeline
  paper/
    tables/                 Tables 4 to 12 and S1 to S10 of the paper (LaTeX)
    figures/                Figures 2 to 12 and S1 (PDF and PNG)
    key_numbers.json        every number quoted in the text
  run_manifest.json         settings and library versions of the run
```

## License

MIT. See `LICENSE`.

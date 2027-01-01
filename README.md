# Credit card fraud detection

How much money does a fraud detector save after we account for false alarms? This project compares XGBoost on the original training data, a smaller sample of genuine payments and a sample with repeated fraud cases.

## Run the simulation

1. [Download Offline_demo.html](./Offline_demo.html?raw=true) and open the saved file in Chrome, Edge or Firefox.
2. Click **Run all 3 models locally**. The browser scores 56,963 validation payments using the models trained with seed 11. No installation or internet connection is needed once the file is saved.
3. Change the cost of a false alarm from 5 to 1. Compare the savings and the number of genuine payments flagged.

The demo opens with saved results. The button runs fresh predictions for seed 11. Other seeds and the five-run averages come from [runs.csv](Baselines/results/runs.csv).

At a cost of 5, the original and oversampled models each caught 43 frauds worth 7,756.23 units in the first run. One raised 12 false alarms and the other raised 4. That difference saved 40 units. Across five runs, the average difference was 12.08 units.

## Run the Python code

Download the repository using **Code → Download ZIP** and extract it, or clone it with Git. Run the commands below from the project folder. The code reads `data/creditcard.zip` directly.

With Python 3, you can check the calculation from the saved results without installing packages.

```sh
python Baselines/demo.py --cost 5
```

For live predictions and training, use Python 3.12 in a virtual environment.

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on macOS or Linux. Then run

```sh
python -m pip install -r Baselines/requirements.txt
python Baselines/demo.py --live --cost 5
python -m unittest discover -s Baselines -v
```

Use `--cost 1`, `--cost 5` or `--cost 10` to compare prices. To train all three models with five random seeds and save a new set of results in `rerun/`, run

```sh
python Baselines/experiment.py --out rerun
python Baselines/demo.py --live --results rerun --cost 5
```

To rebuild the standalone HTML file from the bundled models and results, run `python Baselines/build_demo.py`.

## Data and evaluation

The [ULB and Worldline dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains 284,807 anonymised transactions, including 492 frauds. The original data and the validation subset embedded in the demo are available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). See the [dataset credits](data/README.txt).

Transactions are split in time order. Only training rows are resampled. The [settings](Baselines/results/settings.json) record the seeds, features and time boundaries. The [split file](Baselines/results/splits.csv.gz) lists each row's partition.

**Net savings = fraud value caught − false alarms × cost per false alarm.**

This simulation assumes a correct alert prevents the full payment. The costs are hypothetical. Each cutoff is chosen and evaluated on the same validation period, so the [five-run results](Baselines/results/summary.csv) can be optimistic.

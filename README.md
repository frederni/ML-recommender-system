# TMA4500-IndMat
*Specialization project of Industrial Mathematics*

The explorative project focused on recommender systems for retail data, in particular [this dataset from H&M](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/overview).


**Files of interest**

* `1-explore_data.ipynb`: Exploratory Data Analysis (EDA) of the dataset
* `3-memory-based-cf.ipynb`: Exploratory memory-based collaborative filtering
* `2-collaborative-filtering.py`: Runnable model-based collaborative filtering (`2-collaborative-filtering.ipynb` is the original experiment notebook):
    1) Recommend the *k* most purchased items for all customers
    2) Recommend the *k* most purchased items within each user's most popular `index_group_no`
    3) Baseline machine learning model with transactional data
    4) Extension to model above, connecting side information with multilayer perceptron*
* `utils/metrics.py`: Implementation of the MAP@12 metric


## Benchmark next-week recommendations

Run the chronological comparison on the bundled sample:

```sh
uv run --no-project --python 3.14 --with pandas python chronological_benchmark.py
```

To run it on the full [H&M competition data](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data), supply the downloaded CSV files:

```sh
uv run --no-project --python 3.14 --with pandas python chronological_benchmark.py \
  --transactions dataset/transactions_train.csv --articles dataset/articles.csv
```

By default, the benchmark uses the last three consecutive seven-day windows in the data. Each week compares all-history popularity, global popularity over the previous 28 days, and recent popularity in the customer's most purchased recent `index_group_no`. Category lists are filled from recent global popularity, which in turn is filled from all-history popularity. Repeat purchases are eligible, and MAP@12 scores the same customers for all three variants. Catalog coverage is the share of unique held-out customer–article pairs whose article was purchased before that week's cutoff. Use `--weeks`, `--lookback-days`, and `--k` to change the defaults.

On the bundled sample, mean weekly MAP@12 was **0.005840** for recent global popularity, **0.003704** for recent category popularity, and **0.000000** for all-history popularity. With just 10–13 customers per week, these results are a smoke test; the full data is needed to compare the methods reliably.

## Run the bundled-data random-pair benchmark

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```sh
uv run --no-project --python 3.14 --with torch --with pandas --with scikit-learn --with matplotlib --with tqdm python 2-collaborative-filtering.py -action sample
```

This compares both learned models and both popularity baselines on the same seeded random customer–article pair holdout, using only training purchases for the candidate catalog and excluding previously purchased articles. Customers without positive training history get the global popularity fallback for the learned models. This measures recovery of missing purchases, rather than prediction of future purchases.

On the bundled sample (161 validation customers), category popularity scored **0.001925 MAP@12**, followed by global popularity (0.001085), the extended model (0.000776), and matrix factorization (0.000230). Only 16.7% of the held-out purchase pairs had an article present in the training catalog.

Run the regression tests with:

```sh
uv run --no-project --python 3.14 --with torch --with pandas --with scikit-learn --with matplotlib --with tqdm python -m unittest discover -s tests -v
```

*The extended model architecture is as follows:*
![bilde](https://user-images.githubusercontent.com/23258333/208921023-dd4a38ed-b54f-4486-b4d2-1e07103fdaeb.png)

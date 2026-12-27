# AI competition solutions

My solutions to two machine learning challenges, written as Kaggle scripts.

| File | Challenge | Approach |
| --- | --- | --- |
| `challenge8.py` | Predict which customers of an internet provider will leave | LightGBM, XGBoost and CatBoost combined by rank |
| `challenge4.py`, `challenge4(2).py` | Find and mask personal information in Arabic text | AraBERT, with rules and dictionaries |

## Customer churn

**AUC in cross-validation: 0.9663**, up from 0.9620 for the baseline. Both numbers are for LightGBM alone, averaged over 12 runs.

What made the difference:

* **Finding a data bug.** Amounts such as `59,381.00` were read as missing values, which removed more than 85% of the numbers in three columns.
* **Customer history without a customer ID.** A key is extracted from the free text of each order, and only earlier orders are used, so no information leaks from the future.
* **Validation that respects time.** Four folds, each one trained on the past and tested on what came next.

The reasons for each change, and the ideas that did not work, are at the top of the script.

## Arabic text masking

The model recognises 11 types of personal information. Its predictions are merged with regular expressions and dictionaries, and rare types get more weight during training.

## Running the scripts

They are made for Kaggle notebooks and read the competition data from Kaggle paths. The data is not included here.

# SUPERVISED_LEARNING_PR2_ROBUST-REGRESSIVE-ENGINE
Robust Regression Engine

A notebook-based house price prediction project. It prepares housing data, compares regularized linear, tree-based, and support vector regression models, and evaluates their test-set performance.

## Project contents

- `robust_regression_engine.ipynb` — analysis notebook
- `Advanced_Regression_HousePrice_Dataset_3800.xlsx` — input dataset required by the notebook (not included here)
- `robust_regression_model_evaluation.csv` — comparison table written when the final notebook cell runs

Keep the notebook and the Excel dataset in the same working directory, or update the dataset path in the notebook before running it.

## Requirements

Python 3.9 or later is recommended. Install the libraries used by the notebook:

```bash
python -m pip install pandas numpy scikit-learn openpyxl matplotlib jupyter
```

`openpyxl` is needed for reading `.xlsx` files. Matplotlib is needed for the actual-versus-predicted and residual plots.

## Run the notebook

1. Put `robust_regression_engine.ipynb` and `Advanced_Regression_HousePrice_Dataset_3800.xlsx` in the same folder.
2. Start Jupyter from that folder:

   ```bash
   jupyter lab
   ```

3. Open the notebook and run its cells from top to bottom.

The notebook currently reads the dataset using the Google Colab path `/content/Advanced_Regression_HousePrice_Dataset_3800.xlsx`. For a local Jupyter session, change that line to:

```python
df = pd.read_excel("Advanced_Regression_HousePrice_Dataset_3800.xlsx")
```

## Dataset

The target column is `house_price_inr`. The notebook selects these nine numeric features:

- `area_sqft`
- `bedrooms`
- `bathrooms`
- `location_score`
- `property_age`
- `distance_city_km`
- `near_school`
- `near_metro`
- `crime_rate_index`

Although `sale_date` is used to order observations for time-series cross-validation, it is not included as a model feature. The notebook expects the selected feature and target columns to exist in the input workbook. The `near_school` and `near_metro` columns should be encoded numerically.

## Workflow

The notebook:

1. Inspects dataset shape, types, summary statistics, missing values, and duplicate rows.
2. Splits the selected data into training and test sets (80/20, random state 42).
3. Compares Ridge and Lasso regression, tuning regularization strength (`alpha`) with five-fold cross-validation.
4. Evaluates K-Fold, target-binned Stratified K-Fold, Leave-One-Out, and chronological Time Series Split validation.
5. Fits and tunes a Decision Tree, and fits a Random Forest.
6. Compares linear-kernel and RBF-kernel Support Vector Regression (SVR), including hyperparameter searches.
7. Reports MAE, MSE, RMSE, R², train R², and a simple train/test R²-gap diagnostic.
8. Plots actual versus predicted prices and residuals for the selected model.
9. Saves the model comparison table to `robust_regression_model_evaluation.csv` in the current working directory.

Grid searches use mean absolute error (MAE) as their scoring metric. The final comparison table is sorted by test MAE.

## Metrics

- **MAE**: average absolute prediction error, in the same units as `house_price_inr` (INR if the source data uses INR).
- **MSE**: average squared prediction error.
- **RMSE**: square root of MSE, in the target's units.
- **R²**: proportion of target variance explained by the model; it can be negative when predictions perform worse than a constant-mean baseline.

## Notes before interpreting results

- The notebook chooses the “best” model by the lowest **test-set** MAE. Using the test set for model selection makes the final test score optimistic. For a more reliable final estimate, choose the model using cross-validation or a separate validation set, and reserve the test set for one final evaluation.
- The notebook uses `plt` for plotting but does not import Matplotlib's pyplot in the shown cells. If plotting fails with `NameError: name 'plt' is not defined`, add this import near the top:

  ```python
  import matplotlib.pyplot as plt
  ```

- The notebook first scales `X_train` and `X_test` into NumPy arrays, then some later pipelines apply imputation and scaling again. Consider keeping the original DataFrames for those pipelines so preprocessing is fitted inside each cross-validation fold and the results remain easier to interpret.
- The notebook uses `sale_date` for chronological ordering. Ensure it is parsed as a date in the workbook; otherwise, convert it with `pd.to_datetime(df["sale_date"])` before sorting.
- The notebook’s “accuracy” labels for regression are R² scores, not classification accuracy.

## Reproducibility

Randomized splitting and models use `random_state=42` where specified. Cross-validation and hyperparameter search can take time, especially Leave-One-Out validation and the SVR/Decision Tree grid searches. Runtime depends on dataset size and available CPU resources.


**AUTHOR** 
**PATHAN SAHIL**

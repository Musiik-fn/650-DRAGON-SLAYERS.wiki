
# Function Documentation

## `mean_confidence_interval`

Calculate the mean and confidence interval for a list of numbers.

### Description
This function computes the mean and the confidence interval for a given dataset. It uses the t-distribution to calculate the confidence interval based on the specified confidence level.

### Parameters
- `data` (`list` or `array-like`): A list or array of numerical values.
- `confidence` (`float`, optional): The confidence level for the interval. Defaults to `0.95` (95%).

### Returns
- `tuple`: A tuple containing:
  - `mean` (`float`): The mean of the data.
  - `confidence_interval` (`tuple` of `float`): The lower and upper bounds of the confidence interval.

### Example
```python
data = [1, 2, 3, 4, 5]
mean, ci = mean_confidence_interval(data)
print(mean)  # Output: 3.0
print(ci)    # Output: (1.96, 4.04) for 95% confidence
```

---

## `get_stats`

Analyze numerical features in the dataframe, aggregating by the specified group column.

### Description
This function computes the mean and confidence intervals for numerical features in a pandas DataFrame, grouped by a binary categorical column. It also performs a t-test to determine the p-value for the difference between the two groups.

### Parameters
- `df` (`pd.DataFrame`): The input DataFrame containing the data.
- `group_col` (`str`, optional): The column name to group by. Must be binary (e.g., `0` or `1`). Defaults to `'MORTALITY'`.
- `confidence` (`float`, optional): The confidence level for the intervals. Defaults to `0.95` (95%).

### Returns
- `pd.DataFrame`: A DataFrame containing the following columns for each numerical feature:
  - `Feature`: The name of the feature.
  - `Mean (0) [95% CI]`: Mean and confidence interval for group `0`.
  - `Mean (1) [95% CI]`: Mean and confidence interval for group `1`.
  - `p-value`: The p-value from the t-test comparing the two groups.

### Example
```python
import pandas as pd

df = pd.DataFrame({
    'MORTALITY': [0, 1, 0, 1],
    'AGE': [70, 80, 65, 75],
    'LOS': [10, 20, 5, 15]
})

stats_df = get_stats(df, group_col='MORTALITY')
print(stats_df)
```

---

## `preprocess_outliers`

Detects and caps outliers in non-binary numerical columns of the DataFrame.

### Description
This function identifies outliers in numerical columns (excluding binary numerical columns) based on a specified threshold of standard deviations from the mean. It then caps these outliers to the defined lower and upper bounds. Additionally, it provides summary statistics before and after capping, as well as a summary of the capped values.

### Parameters
- `df` (`pd.DataFrame`): The input DataFrame.
- `threshold` (`float`, optional): The number of standard deviations to define outliers. Defaults to `3`.

### Returns
- `tuple`:
  - `df_capped` (`pd.DataFrame`): DataFrame with outliers capped.
  - `summary_before` (`pd.DataFrame`): Summary statistics before capping.
  - `summary_after` (`pd.DataFrame`): Summary statistics after capping.
  - `capped_summary` (`pd.DataFrame`): Count and percentage of capped values per column.
  - `binary_numerical_cols` (`list`): List of binary numerical columns.

### Example
```python
df_capped, summary_before, summary_after, capped_summary, binary_cols = preprocess_outliers(df, threshold=2)
```

---

## `compare_summary_stats`

Compares summary statistics before and after outlier handling.

### Description
This function takes summary statistics from before and after outlier handling and compares them. It calculates the changes in mean, standard deviation, minimum, and maximum values, both in absolute terms and as percentages. It also includes the count and percentage of capped outliers.

### Parameters
- `summary_before` (`pd.DataFrame`): Summary statistics before handling outliers.
- `summary_after` (`pd.DataFrame`): Summary statistics after handling outliers.
- `capped_summary` (`pd.DataFrame`): Count and percentage of capped values per column.

### Returns
- `pd.DataFrame`: A comparison table showing before and after statistics, changes, and outlier counts.

### Example
```python
comparison = compare_summary_stats(summary_before, summary_after, capped_summary)
print(comparison)
```

---

## `save_dataframe`

Saves a DataFrame to a specified directory with the given filename.

### Description
This utility function saves a pandas DataFrame to a CSV file in the specified directory. It ensures the file is saved correctly and provides a confirmation message upon successful saving.

### Parameters
- `df` (`pd.DataFrame`): The DataFrame to save.
- `filename` (`str`): The name of the file (e.g., `'RandomForestImportance.csv'`).
- `directory` (`Path`): The directory path where the file will be saved.

### Returns
- `None`

### Example
```python
from pathlib import Path

data_directory = Path('/path/to/data')
save_dataframe(df, 'output.csv', data_directory)
```

---

## `save_plot`

Saves the current matplotlib plot to the specified path.

### Description
This utility function saves the currently active matplotlib plot to a file with the specified path and filename. It sets the resolution and layout to ensure the plot is saved with high quality.

### Parameters
- `plot_path` (`Path`): The full path (including filename) where the plot will be saved.

### Returns
- `None`

### Example
```python
from pathlib import Path

plot_directory = Path('/path/to/plots')
save_plot(plot_directory / 'plot.png')
```

---

## `evaluate_model`

Trains the model, performs cross-validation, plots and saves confusion matrix, extracts and plots feature importances, and evaluates on the test set with plots saved.

### Description
This comprehensive function evaluates a machine learning model by performing several tasks:
- Conducts cross-validation and reports accuracy scores.
- Generates and saves a confusion matrix based on cross-validated predictions.
- Extracts feature importances or coefficients and saves both the data and corresponding plots.
- Evaluates the model on a test set, generating classification reports, ROC-AUC scores, and corresponding plots.
- Collects metrics for combined plotting.

### Parameters
- `model`: The machine learning model to evaluate (e.g., `RandomForestClassifier`).
- `model_name` (`str`): Name of the model (e.g., `'Random Forest'`).
- `X_train` (`pd.DataFrame`): Training features.
- `y_train` (`pd.Series`): Training labels.
- `X_test` (`pd.DataFrame`): Testing features.
- `y_test` (`pd.Series`): Testing labels.
- `color` (`str`): Color for the model's plots.
- `data_directory` (`Path`): Directory to save CSV files.
- `plot_directory` (`Path`): Directory to save plot PNGs.
- `kf` (`KFold`): Cross-validation strategy.

### Returns
- `dict`: A dictionary containing ROC and Precision-Recall (PR) metrics:
  - `'fpr'`: False Positive Rates for ROC.
  - `'tpr'`: True Positive Rates for ROC.
  - `'roc_auc'`: ROC-AUC score.
  - `'precision'`: Precision values for PR curve.
  - `'recall'`: Recall values for PR curve.
  - `'average_precision'`: Average Precision score.

### Example
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
from pathlib import Path

model = RandomForestClassifier()
model_name = 'Random Forest'
kf = KFold(n_splits=5)

metrics = evaluate_model(
    model,
    model_name,
    X_train,
    y_train,
    X_test,
    y_test,
    color='green',
    data_directory=Path('/path/to/data'),
    plot_directory=Path('/path/to/plots'),
    kf=kf
)
```

---

## `plot_combined_roc`

Plots ROC curves for all models on a single plot.

### Description
This function takes ROC metrics from multiple models and plots their ROC curves on a single graph for easy comparison. Each model's curve is colored distinctly based on the provided color mapping.

### Parameters
- `model_metrics` (`dict`): Dictionary containing ROC metrics for each model. Each key is the model name, and the value is a dictionary with `'fpr'`, `'tpr'`, and `'roc_auc'`.
- `plot_directory` (`Path`): Directory to save the combined ROC plot.
- `model_colors` (`dict`): Dictionary mapping model names to colors (e.g., `{'Random Forest': 'green'}`).

### Returns
- `None`

### Example
```python
model_metrics = {
    'Random Forest': {'fpr': fpr_rf, 'tpr': tpr_rf, 'roc_auc': roc_auc_rf},
    'Logistic Regression': {'fpr': fpr_lr, 'tpr': tpr_lr, 'roc_auc': roc_auc_lr},
}

model_colors = {
    'Random Forest': 'green',
    'Logistic Regression': 'blue'
}

plot_combined_roc(model_metrics, Path('/path/to/plots'), model_colors)
```

---

## `plot_combined_pr`

Plots Precision-Recall curves for all models on a single plot.

### Description
This function takes Precision-Recall metrics from multiple models and plots their PR curves on a single graph for comparison. Each model's curve is colored based on the provided color mapping.

### Parameters
- `model_metrics` (`dict`): Dictionary containing PR metrics for each model. Each key is the model name, and the value is a dictionary with `'precision'`, `'recall'`, and `'average_precision'`.
- `plot_directory` (`Path`): Directory to save the combined PR plot.
- `model_colors` (`dict`): Dictionary mapping model names to colors (e.g., `{'Random Forest': 'green'}`).

### Returns
- `None`

### Example
```python
model_metrics = {
    'Random Forest': {'precision': precision_rf, 'recall': recall_rf, 'average_precision': ap_rf},
    'Logistic Regression': {'precision': precision_lr, 'recall': recall_lr, 'average_precision': ap_lr},
}

model_colors = {
    'Random Forest': 'green',
    'Logistic Regression': 'blue'
}

plot_combined_pr(model_metrics, Path('/path/to/plots'), model_colors)
```

---
```
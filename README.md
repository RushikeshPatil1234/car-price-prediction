# Car Price Prediction

A machine learning project to predict used car selling prices using Linear Regression. The project compares two categorical encoding strategies — Label Encoding and One-Hot Encoding — to evaluate their impact on model performance.

# Dataset

`cardata.csv` — 301 records of used car listings with 9 columns:

| Column | Description |
|---|---|
| `Car_Name` | Model name of the car |
| `Year` | Year of purchase |
| `Selling_Price` | Price the car is being sold for (target variable) |
| `Present_Price` | Current ex-showroom price |
| `Kms_Driven` | Distance driven (in km) |
| `Fuel_Type` | Petrol / Diesel / CNG |
| `Seller_Type` | Dealer / Individual |
| `Transmission` | Manual / Automatic |
| `Owner` | Number of previous owners |

No missing values were found in any column.

 Project Workflow
1. Exploratory Data Analysis (EDA)
 Inspected structure, data types, and summary statistics (`df.describe()`, `df.isnull().sum()`)
 Visualized the distribution of `Selling_Price`
 Explored relationships between `Selling_Price` and other features (`Owner`, `Transmission`, `Seller_Type`, `Kms_Driven`, `Year`) using scatter plots and box plots

 2. Feature Correlation
 Generated a correlation heatmap (`sns.heatmap` on `df.corr()`) to examine relationships between numeric features and identify predictors most associated with `Selling_Price`

 3. Feature Engineering
Dropped the `Owner` column
Separated features (`x`) from the target variable (`y = Selling_Price`)

4. Categorical Encoding
Two parallel feature sets were built:
One-Hot Encoding** — `pd.get_dummies()` on `Car_Name`, `Fuel_Type`, `Seller_Type`, `Transmission` (with `drop_first=True` to avoid the dummy variable trap), converted to integer type
Label Encoding** — `sklearn.preprocessing.LabelEncoder` applied per categorical column, with fitted encoders stored for reuse on test/new data

5. Feature Scaling
Applied `StandardScaler` to numeric features (`Year`, `Present_Price`, `Kms_Driven`) in the one-hot encoded set
Applied `StandardScaler` to all features in the label encoded set

6. Model Training
Split each encoded dataset into train/test sets (80/20, `random_state=42`)
Trained a **Linear Regression** model separately on:
  The one-hot encoded + scaled dataset
  The label encoded + scaled dataset

 7. Model Evaluation
- Evaluated both models on the test set using **R²** (and Adjusted R²)

## Results

Encoding Method  R² Score 
One-Hot Encoding = 0.6186 
Label Encoding = 0.8466 

Label Encoding produced a notably higher R² than One-Hot Encoding on this dataset and model.

> **Note on Adjusted R²:** the one-hot encoded feature set produced a large number of columns (one per car model) relative to the number of test rows (61). This makes `n - p - 1` in the adjusted R² formula very small, which inflated the adjusted score to a mathematically invalid value (>1) that doesn't reflect true model quality. Adjusted R² is only reliable when the number of features is small relative to the sample size — it's better suited to the label-encoded set here, or would need a larger test set / fewer dummy columns for the one-hot case.

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib / Seaborn (EDA and visualization)



## Key Takeaway

On this dataset, Label Encoding outperformed One-Hot Encoding for Linear Regression, largely because `Car_Name` has many unique categories — one-hot encoding it creates a high-dimensional, sparse feature space relative to the ~300-row dataset, which hurts a linear model's ability to generalize. Label Encoding keeps dimensionality low but introduces an artificial ordinal relationship between car names; in a larger dataset, or with a non-linear/tree-based model, one-hot encoding would typically be the safer choice despite this result.

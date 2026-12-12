# Lasso-Regression


## Project Overview

This project explores **Lasso Regression**, a regularised Linear Regression algorithm, as part of my journey into understanding classical Machine Learning algorithms with Scikit-learn.

Having previously explored Linear Regression and Ridge Regression, this project focuses on understanding how Lasso Regression works, how it differs from Ridge Regression, and how its L1 regularisation technique can perform automatic feature selection by shrinking some coefficients to exactly zero.

The primary objective of this project is learning and experimentation, not building a production-ready predictive model. Therefore, extensive Exploratory Data Analysis (EDA) and data cleaning were not performed. The only data-cleaning operation was removing rows containing missing values.

**Medium Article:** [From Linear Regression to Ridge, and Now Lasso Regression](https://medium.com/@adedokunjuliusayobami/from-linear-regression-to-ridge-and-now-lasso-regression-51f146ea95ea)

## Learning Objectives

The key learning objectives of this project were:

- Understand the mathematical intuition behind Lasso Regression.
- Understand the difference between L1 and L2 regularisation.
- Understand how Lasso Regression can perform automatic feature selection.
- Understand why Lasso Regression can shrink coefficients to exactly zero while Ridge Regression generally cannot.
- Explore Coordinate Descent and its role in optimising Lasso Regression.
- Understand how soft thresholding works during coefficient optimisation.
- Learn how regularisation strength (`alpha`) influences model complexity and feature selection.
- Understand the importance of feature scaling when working with regularised regression models.
- Compare `LassoCV` and `GridSearchCV` for hyperparameter tuning.
- Understand the relationship between `max_iter` and `tol` during model convergence.
- Evaluate model performance using regression metrics and cross-validation.
- Explore the Lasso regularisation path and learning curve.

## Dataset

The project uses the California Housing dataset (`housing.csv`), which contains information about housing districts in California.

The objective is to predict the median house value (`median_house_value`) using the other available features.

**Initial data preparation:**

- Loaded the dataset using Pandas.
- Inspected the dataset using `info()` and `describe()`.
- Identified missing values using `isnull().sum()`.
- Removed rows containing missing values using `dropna()`.
- Separated the independent variables (features) from the dependent variable (target).
- Applied categorical encoding to convert categorical features into numerical representations.

**Dataset after removing missing values:**

- Rows: 20,433
- Columns: 10
- Independent variables: 9
- Dependent variable: `median_house_value`

After categorical encoding using `pd.get_dummies()` with `drop_first=True`, the independent variables increased from 9 to 12 columns.

## Technologies Used

- **Python:** Primary programming language.
- **Pandas:** Data loading, manipulation, and preprocessing.
- **NumPy:** Numerical computations and generation of alpha values.
- **Matplotlib:** Model visualisation, regularisation path, and learning curve.
- **Scikit-learn:** Data preprocessing, model implementation, hyperparameter tuning, cross-validation, and model evaluation.
- **Google Colab:** Development and experimentation environment.

**Scikit-learn components explored:**

- `StandardScaler`
- `train_test_split`
- `Lasso`
- `LassoCV`
- `GridSearchCV`
- `cross_val_score`
- `lasso_path`
- `mean_squared_error`
- `root_mean_squared_error`
- `r2_score`

## Implementation

### 1. Data Loading and Preprocessing

Loaded the dataset using Pandas and inspected its structure, statistical summary, and missing values.

Removed rows containing missing values, separated the features from the target variable, and applied one-hot encoding to the categorical feature using `pd.get_dummies()`.

### 2. Train-Test Split

Split the dataset into training and testing sets using an 80:20 ratio.

Used `random_state=42` to ensure reproducibility.

### 3. Feature Scaling

Lasso Regression is sensitive to feature scales. Therefore, StandardScaler was used to standardise the features.

To prevent data leakage, the scaler was fitted using only the training data. The fitted scaler was subsequently used to transform both the training and testing datasets.

### 4. Model Training

Implemented Lasso Regression using Scikit-learn.

Explored how the model optimises coefficients through Coordinate Descent and how soft thresholding encourages some coefficients to become exactly zero.

The final model was trained using the selected regularisation strength:

`alpha = 54.62277217684348`

Also inspected the model coefficients, intercept, number of iterations, and duality gap.

## Hyperparameter Tuning

The regularisation strength (`alpha`) is an important hyperparameter in Lasso Regression because it determines how strongly the model penalises large coefficients.

Two approaches were explored to identify a suitable alpha value:

**1. LassoCV**

Used `LassoCV` with:

- Alpha candidates: `np.logspace(-4, 4, 100)`
- Cross-validation folds: 10

LassoCV uses mean squared error for its alpha selection by default.

**2. GridSearchCV**

Used `GridSearchCV` with:

- Estimator: `Lasso()`
- Parameter grid: `np.logspace(-4, 4, 100)`
- Cross-validation folds: 10
- Scoring: `neg_mean_squared_error`
- `n_jobs=-1`

Explicitly specified `neg_mean_squared_error` to ensure that GridSearchCV and LassoCV used the same evaluation objective when selecting alpha.

Both approaches returned the same optimal alpha:

**Best Alpha: 54.62277217684348**

This value was subsequently used to train the final Lasso Regression model.

## Model Evaluation

The trained model was evaluated using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

Evaluation was performed on both training and testing datasets.

### Cross-Validation

Performed 10-fold cross-validation using only the training dataset.

Used R² as the evaluation metric to assess how consistently the model performed across different training and validation splits.

The testing dataset remained separate for final model evaluation.

### Learning Curve

Explored the learning curve to understand how model performance changes as more training data is introduced.

The learning curve was used to investigate whether the model was underfitting, overfitting, generalising well, or approaching a performance plateau.

### Lasso Regularisation Path

Used Scikit-learn's `lasso_path` to visualise how different alpha values influence the model coefficients.

This helped demonstrate how increasing regularisation strength progressively shrinks coefficients and can eventually force some coefficients to exactly zero.

### Observations

- The training MSE and RMSE were slightly better than the testing MSE and RMSE.
- The testing R² was slightly higher than the training R².
- The cross-validation average R² was relatively close to the training R².
- One cross-validation fold performed noticeably worse than the others and requires further investigation.
- The learning curve suggested that the model had plateaued at a relatively low performance level.
- Increasing alpha progressively reduced coefficient values, with more coefficients eventually becoming zero.

## Key Observations and Lessons Learnt

This project provided several important insights into Lasso Regression and regularised machine learning models.

**1. Lasso Regression performs automatic feature selection.**

Unlike Ridge Regression, which generally shrinks coefficients towards zero without making them exactly zero, Lasso Regression can force coefficients to exactly zero.

Features whose coefficients become zero are excluded from the model's predictions.

**2. Regularisation strength influences feature selection.**

A weak regularisation strength may retain most or all features, while a stronger regularisation strength can eliminate more features.

However, excessively strong regularisation can cause underfitting.

**3. Feature selection is not guaranteed.**

Despite using Lasso Regression, the final model did not eliminate any features. All coefficients were shrunk towards zero, but none became exactly zero.

This demonstrated that using Lasso Regression does not automatically mean feature selection will occur. The regularisation strength and dataset characteristics matter.

**4. Understanding model convergence is important.**

During experimentation, I encountered a convergence warning from Scikit-learn for the first time.

I learned the importance of the `max_iter` and `tol` parameters.

- `max_iter` determines the maximum number of iterations the optimisation algorithm can perform.
- `tol` determines the convergence tolerance.

I discovered that a smaller tolerance can require more iterations because the optimisation algorithm must satisfy a stricter convergence criterion.

My final model was configured with `max_iter=1000` and `tol=1e-6`, but it converged after 269 iterations.

**5. Cross-validation should use the training dataset.**

I also corrected an earlier mistake in my approach to cross-validation.

Cross-validation was performed using the training split rather than the entire dataset, keeping the test set separate for final evaluation.

**6. Lasso Regression has limitations.**

Lasso Regression can be unstable when selecting features, particularly when dealing with highly correlated features.

A feature selected in one training sample might be eliminated when the training data changes.

This introduced me to Elastic Net Regression, which combines L1 and L2 regularisation to help improve feature-selection stability.

## Conclusion

Exploring Lasso Regression has helped me understand another important approach to regularised Linear Regression.

After exploring Linear Regression, Ridge Regression, and Lasso Regression, I now have a better understanding of how these three algorithms approach prediction problems, their differences, their limitations, and when they may be useful.

One of my biggest takeaways from this project is that understanding a machine learning algorithm goes beyond knowing how to instantiate a model and call `.fit()`.

It involves understanding its objective function, optimisation process, hyperparameters, assumptions, limitations, and evaluation techniques.

This project is another step in my journey towards becoming a highly skilled Machine Learning and AI Engineer.

**Next:** Elastic Net Regression.


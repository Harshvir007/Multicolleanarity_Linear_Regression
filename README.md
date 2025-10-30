# Multicolleanarity_Linear_Regression

1. How We Find Multicollinearity
You mentioned using the Pearson coefficient. This is a great first step!
•	What it does: A correlation matrix (using Pearson) shows you the pairwise relationship between two variables. If you see $X_1$ and $X_2$ have a correlation of 0.95, you definitely have a problem.
•	The Limitation: What if $X_1$ isn't highly correlated with any single variable, but it can be almost perfectly predicted by $X_2 + X_3$? Pearson won't catch this "multi-variable" collinearity.
The Better Tool: VIF
The standard tool for this is the Variance Inflation Factor (VIF).1
•	What it does: VIF calculates a score for each independent variable. It essentially runs a linear regression using that variable as the target and all other independent variables as predictors.
•	How to read it: It measures how much the variance of a coefficient is "inflated" by its relationship with other predictors.2
o	VIF = 1: No correlation. This is ideal.
o	VIF > 5: This is a red flag.
o	VIF > 10: This indicates high multicollinearity and is a cause for concern.3
So, while you start with a correlation matrix, you should confirm multicollinearity by calculating the VIF for each variable.
________________________________________
2. How Ridge Regression Solves It

"shrinks the cofficients"
•	The Problem: In a normal linear regression with multicollinearity, the coefficient estimates become very unstable.4 A tiny change in your data can cause one coefficient to shoot up to +1000 and its correlated partner to drop to -950. They are large, have high variance, and can't be trusted.
•	The Solution (Ridge): Ridge Regression adds a penalty term to the loss function.5 This penalty is the sum of the squares of all the coefficients (called an L2 penalty).
Loss Function = (Actual - Predicted)² + $\lambda \sum \beta_i^2$
This penalty makes it "costly" for the model to have large coefficients. To minimize the total loss, the model is forced to shrink all coefficients towards zero (though not exactly to zero).6 It often shrinks the coefficients of correlated variables together, distributing the "importance" between them instead of picking one and making its coefficient huge.7
________________________________________
3. The Result: Preventing Overfitting

Multicollinearity is a classic cause of high variance, which is the very definition of overfitting. The model has learned the noise and specific quirks of your training data (by having those huge, unstable coefficients).
By penalizing large coefficients, Ridge Regression introduces a small amount of bias in exchange for a significant reduction in variance.8 This trade-off results in a model that is more robust, more stable, and performs much better on unseen data.
Summary

"In datasets with multicollinearity, we first detect it using a correlation matrix (Pearson) and then quantify it using VIF. To fix it, we use Ridge Regression, which adds an L2 penalty to shrink the unstable coefficients.9 This process reduces the model's variance and prevents overfitting.


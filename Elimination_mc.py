import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# --- 1. Load the Data ---
try:
    df = pd.read_csv('multicollinear_data.csv')
    print("--- Data Head ---")
    print(df.head())
    print("\n")

    # Define our features (X) and target (y)
    X = df[['X1', 'X2', 'X3', 'X4']]
    y = df['y']

    # --- 2. Correlation Matrix ---
    print("--- Correlation Matrix ---")
    corr_matrix = X.corr()
    print(corr_matrix)
    print("\n")
    
    # Plotting the heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Heatmap of Features')
    plt.savefig('correlation_heatmap.png')
    print("Correlation heatmap saved as 'correlation_heatmap.png'")
    print("\n")


    # --- 3. Calculate Variance Inflation Factor (VIF) ---
    # VIF is calculated on the features (X)
    # It's good practice to add a constant for VIF calculation
    # (as it's like an 'intercept' in the VIF regression)
    from statsmodels.tools.tools import add_constant
    X_const = add_constant(X)
    
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_const.columns
    vif_data["VIF"] = [variance_inflation_factor(X_const.values, i) 
                       for i in range(X_const.shape[1])]

    print("--- Variance Inflation Factor (VIF) ---")
    # Don't show the 'const' VIF, as it's not a real feature
    print(vif_data[vif_data["feature"] != "const"])
    print("\n")
    # Note: VIF values for X1, X2, and X4 will be very high!

    # --- 4. Standard Linear Regression ---
    # For regression, it's best to scale data, especially for regularized models
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    lin_reg = LinearRegression()
    lin_reg.fit(X_train, y_train)
    
    print("--- Standard Linear Regression Coefficients ---")
    print("R-squared score:", lin_reg.score(X_test, y_test))
    coef_lin = pd.Series(lin_reg.coef_, index=X.columns)
    print(coef_lin)
    print("\n")
    # Note: Coefficients for X1, X2, X4 might be very large and counter-intuitive

    # --- 5. Ridge Regression ---
    # alpha is the penalty term (lambda). A common default to start is 1.0
    ridge_reg = Ridge(alpha=1.0)
    ridge_reg.fit(X_train, y_train)
    
    print("--- Ridge Regression (alpha=1.0) Coefficients ---")
    print("R-squared score:", ridge_reg.score(X_test, y_test))
    coef_ridge = pd.Series(ridge_reg.coef_, index=X.columns)
    print(coef_ridge)
    print("\n")

    # --- 6. Compare Coefficients ---
    coef_comparison = pd.DataFrame({
        "Linear Regression": coef_lin,
        "Ridge Regression": coef_ridge
    })
    print("--- Coefficient Comparison ---")
    print(coef_comparison)
    
except FileNotFoundError:
    print("Error: 'multicollinear_data.csv' not found.")
except Exception as e:
    print(f"An error occurred: {e}")
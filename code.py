#dataset creation

import pandas as pd
import numpy as np

# Set a random seed for reproducibility
np.random.seed(42)

# 1. Create independent base variables
X1 = np.random.randn(100, 1)
X2 = np.random.randn(100, 1)
X3 = np.random.randn(100, 1)

# 2. Create a variable that is highly collinear with X1 and X2
# X4 = 0.8*X1 + 0.7*X2 + small_noise
noise = np.random.randn(100, 1) * 0.1  # Small amount of noise
X4 = 0.8 * X1 + 0.7 * X2 + noise

# 3. Create the target variable 'y'
# y = 2*X1 + 3*X2 - 0.5*X3 + 1.5*X4 + intercept + error
error = np.random.randn(100, 1) * 0.5
y = 2 * X1 + 3 * X2 - 0.5 * X3 + 1.5 * X4 + 5 + error

# 4. Combine into a DataFrame
data = np.hstack([X1, X2, X3, X4, y])
df = pd.DataFrame(data, columns=['X1', 'X2', 'X3', 'X4', 'y'])

# 5. Save to CSV
df.to_csv('multicollinear_data.csv', index=False)

print("Dataset 'multicollinear_data.csv' has been created successfully!")




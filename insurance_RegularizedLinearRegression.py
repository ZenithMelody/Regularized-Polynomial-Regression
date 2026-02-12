import numpy as np
import pandas as pd  # pip install pandaspip install seaborn
import matplotlib.pyplot as plt 
import seaborn as sns # pip install seaborn

from sklearn.model_selection import train_test_split # pip install scikitlearn
from sklearn.linear_model import LinearRegression, Ridge # Added Ridge (The Compressor)
from sklearn.preprocessing import PolynomialFeatures, StandardScaler # Added Octaver & Gain
from sklearn import metrics

# --- Load Data ---
url = 'https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv'
df = pd.read_csv(url)
df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop('charges', axis=1) 
y = df_encoded['charges']

# --- Tuning ---
# Tuning: Polynomial Features
# Tweak: Change 'degree' to 2 or 3.
# What it does: Lets the "straight line" bend into a curve. 
# Use this if your "Actual vs Predicted" graph looks like a banana instead of a straight line.
poly = PolynomialFeatures(degree=3, include_bias=False) # degree=1 means no effect (clean signal)
X_poly = poly.fit_transform(X)

# Tuning: StandardScaler
# Tweak: fit_transform(X_train)
# What it does: Normalizes all features (Age vs BMI) to the same scale.
# Use this to ensure one high-number feature doesn't "clip" the others.
scaler = StandardScaler()

X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.3, random_state=42)

# --- Select/Train Model ---
# Model: Ridge Regression
# Tweak: alpha=1.0. 
# - Higher Alpha: More compression. Prevents the model from overreacting to "noisy" patients.
# - Alpha=0: Regular Linear Regression (No compression).
model = Ridge(alpha=1) 
model.fit(X_train, y_train)

# --- Evaluation ---
y_pred = model.predict(X_test)

print("--- Model Performance ---")
print(f"R2: {metrics.r2_score(y_test, y_pred):.4f}")
print(f"RMSE: ${np.sqrt(metrics.mean_squared_error(y_test, y_pred)):.2f}")
print("-" * 40)

# --- Coefficients ---
# If you used PolynomialFeatures, the column names will change, so we use poly.get_feature_names_out()
coeff_df = pd.DataFrame(model.coef_, poly.get_feature_names_out(X.columns), columns=['Impact ($)'])
print(coeff_df)

# --- Graph ---
# 1. Get absolute values to find the biggest movers (positive or negative)
coeff_df['Abs_Impact'] = coeff_df['Impact ($)'].abs()
top_features = coeff_df.sort_values(by='Abs_Impact', ascending=False).head(15)

# 2. Plot only top 15
plt.figure(figsize=(10, 6))
sns.barplot(x=top_features['Impact ($)'], y=top_features.index, palette='viridis')
plt.title('Top 15 Drivers of Patient Spending (Degree 3 Model)')
plt.xlabel('Impact on Charges ($)')
plt.ylabel('Feature Combination')
plt.grid(True, axis='x', linestyle='--', alpha=0.5)
plt.tight_layout() # Ensures the labels don't get cut off
plt.show()

# --- Prediction ---
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual patient spending ($)')
plt.ylabel('Predicted patient spending ($)')
plt.title('Actual vs. Predicted')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# --- Intercept ---
print(f"Base Price (Intercept): ${model.intercept_:.2f}")
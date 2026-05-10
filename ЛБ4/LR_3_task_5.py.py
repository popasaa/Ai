import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

np.random.seed(42)

m = 100
X = 6 * np.random.rand(m, 1) - 5
y = 0.5 * X ** 2 + X + 2 + np.random.randn(m, 1)

# ---------------- Лінійна регресія ----------------
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_lin_pred = lin_reg.predict(X)

# ---------------- Поліноміальна регресія ----------------
poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X)

lin_reg_poly = LinearRegression()
lin_reg_poly.fit(X_poly, y)
y_poly_pred = lin_reg_poly.predict(X_poly)

# ---------------- Метрики ----------------
print("Linear Regression:")
print("Intercept =", lin_reg.intercept_[0])
print("Coefficient =", lin_reg.coef_[0][0])
print("R2 =", round(r2_score(y, y_lin_pred), 2))
print("MAE =", round(mean_absolute_error(y, y_lin_pred), 2))
print("MSE =", round(mean_squared_error(y, y_lin_pred), 2))

print("\nPolynomial Regression:")
print("Intercept =", lin_reg_poly.intercept_[0])
print("Coefficients =", lin_reg_poly.coef_[0])
print("R2 =", round(r2_score(y, y_poly_pred), 2))
print("MAE =", round(mean_absolute_error(y, y_poly_pred), 2))
print("MSE =", round(mean_squared_error(y, y_poly_pred), 2))

# ---------------- Графік ----------------
plt.scatter(X, y, color='blue', label='Data')

sorted_idx = np.argsort(X[:, 0])

plt.plot(X[sorted_idx], y_lin_pred[sorted_idx],
         color='red', linewidth=2, label='Linear Regression')

plt.plot(X[sorted_idx], y_poly_pred[sorted_idx],
         color='green', linewidth=2, label='Polynomial Regression')

plt.xlabel("X")
plt.ylabel("y")
plt.title("Task 2.5 Regression Comparison")
plt.legend()
plt.show()

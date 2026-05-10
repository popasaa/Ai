
# У ТЕБЕ ПОМИЛКА ЧЕРЕЗ НЕПРАВИЛЬНУ НАЗВУ ФАЙЛУ
# data_adaboost.txt у папці немає.
# Використай правильний файл:
# data_random_forests.txt

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

# -----------------------------
# Завантаження даних
# -----------------------------
input_file = 'data_random_forests.txt'
data = np.loadtxt(input_file, delimiter=',')

X = data[:, :-1]
y = data[:, -1]

# -----------------------------
# Графік 1: Вхідні дані
# -----------------------------
plt.figure(figsize=(8, 6))

plt.scatter(
    X[y == 0, 0],
    X[y == 0, 1],
    color='red',
    marker='o',
    label='Class 0'
)

plt.scatter(
    X[y == 1, 0],
    X[y == 1, 1],
    color='blue',
    marker='s',
    label='Class 1'
)

plt.scatter(
    X[y == 2, 0],
    X[y == 2, 1],
    color='green',
    marker='^',
    label='Class 2'
)

plt.title("Input Data for AdaBoost")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

# -----------------------------
# Побудова AdaBoost
# -----------------------------
classifier = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    n_estimators=200,
    random_state=7
)

classifier.fit(X, y)

# -----------------------------
# Оцінка точності
# -----------------------------
accuracy = cross_val_score(
    classifier,
    X,
    y,
    scoring='accuracy',
    cv=3
)

print("AdaBoost accuracy =",
      round(100 * accuracy.mean(), 2), "%")

# -----------------------------
# Межі класифікації
# -----------------------------
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

Z = classifier.predict(
    np.c_[xx.ravel(), yy.ravel()]
)

Z = Z.reshape(xx.shape)

# -----------------------------
# Графік 2: AdaBoost
# -----------------------------
plt.figure(figsize=(8, 6))

plt.contourf(xx, yy, Z, alpha=0.4)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    edgecolors='k'
)

plt.title("AdaBoost Classifier")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)
plt.show()

input("Натисніть Enter для завершення...")

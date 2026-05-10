
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import cross_val_score

input_file = 'data_random_forests.txt'
data = np.loadtxt(input_file, delimiter=',')

X = data[:, :-1]
y = data[:, -1]

# ---------------- Random Forest ----------------
rf_classifier = RandomForestClassifier(
    n_estimators=100,
    max_depth=4,
    random_state=0
)

rf_classifier.fit(X, y)

rf_accuracy = cross_val_score(
    rf_classifier, X, y,
    scoring='accuracy',
    cv=3
)

print("Random Forest accuracy:",
      round(100 * rf_accuracy.mean(), 2), "%")

# ---------------- Extra Trees ----------------
et_classifier = ExtraTreesClassifier(
    n_estimators=100,
    max_depth=4,
    random_state=0
)

et_classifier.fit(X, y)

et_accuracy = cross_val_score(
    et_classifier, X, y,
    scoring='accuracy',
    cv=3
)

print("Extra Trees accuracy:",
      round(100 * et_accuracy.mean(), 2), "%")

# ---------------- Графік 1: вхідні дані ----------------
plt.figure(figsize=(8, 6))

plt.scatter(X[y == 0, 0], X[y == 0, 1], c='red', marker='o', label='Class 0')
plt.scatter(X[y == 1, 0], X[y == 1, 1], c='blue', marker='s', label='Class 1')
plt.scatter(X[y == 2, 0], X[y == 2, 1], c='green', marker='^', label='Class 2')

plt.title('Input data')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True)
plt.show()

# ---------------- Функція для меж класифікації ----------------
def plot_classifier(classifier, X, y, title):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.02),
        np.arange(y_min, y_max, 0.02)
    )

    Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.4)

    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k')

    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.grid(True)
    plt.show()

# ---------------- Графік 2: Random Forest ----------------
plot_classifier(
    rf_classifier,
    X,
    y,
    'Random Forest Classifier'
)

# ---------------- Графік 3: Extra Trees ----------------
plot_classifier(
    et_classifier,
    X,
    y,
    'Extra Trees Classifier'
)

input("Натисніть Enter для завершення...")

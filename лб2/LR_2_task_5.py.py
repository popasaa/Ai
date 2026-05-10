# ==========================================
# ЛР 2.5 — Ridge Classifier для Iris
# ==========================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeClassifier
from sklearn import metrics
from sklearn.metrics import confusion_matrix


# Завантаження Iris
iris = load_iris()

X = iris.data
y = iris.target


# Розбиття на навчальну і тестову вибірки
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=0
)


# Створення Ridge-класифікатора
clf = RidgeClassifier(
    tol=1e-2,
    solver="sag"
)


# Навчання
clf.fit(Xtrain, ytrain)


# Прогноз
ypred = clf.predict(Xtest)


# Метрики якості
print("Accuracy:", np.round(metrics.accuracy_score(ytest, ypred), 4))

print("Precision:", np.round(
    metrics.precision_score(ytest, ypred, average="weighted"),
    4
))

print("Recall:", np.round(
    metrics.recall_score(ytest, ypred, average="weighted"),
    4
))

print("F1 Score:", np.round(
    metrics.f1_score(ytest, ypred, average="weighted"),
    4
))

print("Cohen Kappa Score:", np.round(
    metrics.cohen_kappa_score(ytest, ypred),
    4
))

print("Matthews Corrcoef:", np.round(
    metrics.matthews_corrcoef(ytest, ypred),
    4
))

print("\nClassification Report:\n")
print(metrics.classification_report(ytest, ypred))


# Матриця помилок
mat = confusion_matrix(ytest, ypred)

sns.heatmap(
    mat.T,
    square=True,
    annot=True,
    fmt="d",
    cbar=False,
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("True label")
plt.ylabel("Predicted label")
plt.title("Confusion Matrix - Ridge Classifier")

plt.savefig("Confusion.jpg")
plt.show()

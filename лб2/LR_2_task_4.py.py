# =====================================================
# ЛР 2.4 — Порівняння класифікаторів для income_data
# =====================================================

import numpy as np
from sklearn import preprocessing

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold

from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from matplotlib import pyplot as plt


# ---------------------------
# Файл
# ---------------------------
input_file = "income_data.txt"


# ---------------------------
# Читання
# ---------------------------
X = []

count_class1 = 0
count_class2 = 0

max_datapoints = 5000

with open(input_file, "r") as f:

    for line in f.readlines():

        if count_class1 >= max_datapoints and count_class2 >= max_datapoints:
            break

        if "?" in line:
            continue

        data = line.strip().split(", ")

        if data[-1] == "<=50K" and count_class1 < max_datapoints:
            X.append(data)
            count_class1 += 1

        elif data[-1] == ">50K" and count_class2 < max_datapoints:
            X.append(data)
            count_class2 += 1


# ---------------------------
# Перетворення
# ---------------------------
X = np.array(X)

label_encoder = []

X_encoded = np.empty(X.shape)

for i, item in enumerate(X[0]):

    if item.isdigit():
        X_encoded[:, i] = X[:, i]

    else:
        encoder = preprocessing.LabelEncoder()
        X_encoded[:, i] = encoder.fit_transform(X[:, i])
        label_encoder.append(encoder)


# ---------------------------
# Дані
# ---------------------------
X_data = X_encoded[:, :-1].astype(int)

y = X_encoded[:, -1].astype(int)


# ---------------------------
# Train/Test
# ---------------------------
X_train, X_validation, Y_train, Y_validation = train_test_split(
    X_data,
    y,
    test_size=0.2,
    random_state=1
)


# ---------------------------
# Моделі
# ---------------------------
models = []

models.append((
    'LR',
    LogisticRegression(
        solver='liblinear',
        max_iter=1000
    )
))

models.append((
    'LDA',
    LinearDiscriminantAnalysis()
))

models.append((
    'KNN',
    KNeighborsClassifier()
))

models.append((
    'CART',
    DecisionTreeClassifier()
))

models.append((
    'NB',
    GaussianNB()
))

models.append((
    'SVM',
    SVC(gamma='scale')
))


# ---------------------------
# Оцінювання
# ---------------------------
results = []
names = []

print("========== ПОРІВНЯННЯ АЛГОРИТМІВ ==========")

for name, model in models:

    kfold = StratifiedKFold(
        n_splits=10,
        random_state=1,
        shuffle=True
    )

    cv_results = cross_val_score(
        model,
        X_train,
        Y_train,
        cv=kfold,
        scoring='accuracy'
    )

    results.append(cv_results)
    names.append(name)

    print(
        "%s: %.4f (%.4f)"
        % (
            name,
            cv_results.mean(),
            cv_results.std()
        )
    )


# ---------------------------
# BoxPlot
# ---------------------------
plt.figure(figsize=(10, 6))

plt.boxplot(
    results,
    labels=names
)

plt.title("Algorithm Comparison - income_data")

plt.show()

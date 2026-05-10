# ==========================================
# ЛР 2.2 — Нелінійний SVM (poly / rbf / sigmoid)
# ==========================================

import numpy as np

from sklearn import preprocessing
from sklearn.svm import SVC

from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score


# ---------------------------
# Файл
# ---------------------------
input_file = "income_data.txt"


# ---------------------------
# Читання даних
# ---------------------------
X = []

count_class1 = 0
count_class2 = 0

max_datapoints = 3000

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
# Ознаки / мітки
# ---------------------------
X_data = X_encoded[:, :-1].astype(int)

y = X_encoded[:, -1].astype(int)


# ---------------------------
# Розбиття
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_data,
    y,
    test_size=0.2,
    random_state=5
)


# ---------------------------
# Ядра
# ---------------------------
kernels = ["poly", "rbf", "sigmoid"]


# ---------------------------
# Навчання
# ---------------------------
for kernel in kernels:

    print("\n==============================")
    print("ЯДРО:", kernel.upper())
    print("==============================")

    classifier = SVC(
        kernel=kernel,
        gamma="scale"
    )

    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted"
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted"
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted"
    )

    print("Accuracy : {:.2f}%".format(accuracy * 100))
    print("Precision: {:.2f}%".format(precision * 100))
    print("Recall   : {:.2f}%".format(recall * 100))
    print("F1 Score : {:.2f}%".format(f1 * 100))

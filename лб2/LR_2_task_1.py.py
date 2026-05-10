# ==========================================
# ЛР 2.1 — Лінійний SVM для income_data.txt
# ==========================================

import numpy as np

from sklearn import preprocessing
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsOneClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score


# ---------------------------
# Вхідний файл
# ---------------------------
input_file = "income_data.txt"


# ---------------------------
# Читання даних
# ---------------------------
X = []

count_class1 = 0   # <=50K
count_class2 = 0   # >50K

max_datapoints = 25000

with open(input_file, "r") as f:

    for line in f.readlines():

        # обмеження кількості
        if count_class1 >= max_datapoints and count_class2 >= max_datapoints:
            break

        # пропускаємо пропущені значення
        if "?" in line:
            continue

        data = line.strip().split(", ")

        # клас 1
        if data[-1] == "<=50K" and count_class1 < max_datapoints:
            X.append(data)
            count_class1 += 1

        # клас 2
        elif data[-1] == ">50K" and count_class2 < max_datapoints:
            X.append(data)
            count_class2 += 1


# ---------------------------
# Перетворення в numpy
# ---------------------------
X = np.array(X)


# ---------------------------
# Кодування текстових ознак
# ---------------------------
label_encoder = []

X_encoded = np.empty(X.shape)

for i, item in enumerate(X[0]):

    # число
    if item.isdigit():
        X_encoded[:, i] = X[:, i]

    # текст
    else:
        encoder = preprocessing.LabelEncoder()
        X_encoded[:, i] = encoder.fit_transform(X[:, i])
        label_encoder.append(encoder)


# ---------------------------
# Ознаки та мітки
# ---------------------------
X_data = X_encoded[:, :-1].astype(int)

y = X_encoded[:, -1].astype(int)


# ---------------------------
# Розбиття 80/20
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_data,
    y,
    test_size=0.2,
    random_state=5
)


# ---------------------------
# Створення класифікатора
# ---------------------------
classifier = OneVsOneClassifier(
    LinearSVC(random_state=0, max_iter=10000)
)


# ---------------------------
# Навчання
# ---------------------------
classifier.fit(X_train, y_train)


# ---------------------------
# Прогноз
# ---------------------------
y_pred = classifier.predict(X_test)


# ---------------------------
# Метрики
# ---------------------------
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


print("========== ЯКІСТЬ МОДЕЛІ ==========")
print("Accuracy : {:.2f}%".format(accuracy * 100))
print("Precision: {:.2f}%".format(precision * 100))
print("Recall   : {:.2f}%".format(recall * 100))
print("F1 Score : {:.2f}%".format(f1 * 100))


# ---------------------------
# Тестова точка
# ---------------------------
input_data = [
    '37',
    'Private',
    '215646',
    'HS-grad',
    '9',
    'Never-married',
    'Handlers-cleaners',
    'Not-in-family',
    'White',
    'Male',
    '0',
    '0',
    '40',
    'United-States'
]


# ---------------------------
# Кодування тестової точки
# ---------------------------
input_data_encoded = []
encoder_index = 0

for item in input_data:

    if item.isdigit():
        input_data_encoded.append(int(item))

    else:
        input_data_encoded.append(
            int(label_encoder[encoder_index].transform([item])[0])
        )

        encoder_index += 1


input_data_encoded = np.array(input_data_encoded).reshape(1, -1)


# ---------------------------
# Передбачення
# ---------------------------
predicted_class = classifier.predict(input_data_encoded)


# Декодування
income_result = label_encoder[-1].inverse_transform(predicted_class)


print("\n========== ПРОГНОЗ ==========")
print("Прогнозований клас:", income_result[0])

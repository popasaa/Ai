# ==========================
# ЛР 2.3 — Класифікація Iris
# ==========================

import numpy as np
from pandas import read_csv
from pandas.plotting import scatter_matrix
from matplotlib import pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC


# ==========================
# КРОК 1. Завантаження даних
# ==========================

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/iris.csv"

names = [
    'sepal-length',
    'sepal-width',
    'petal-length',
    'petal-width',
    'class'
]

dataset = read_csv(url, names=names)

print("Перші 10 рядків:")
print(dataset.head(10))

print("\nРозмір датасету:")
print(dataset.shape)

print("\nСтатистика:")
print(dataset.describe())

print("\nКількість екземплярів кожного класу:")
print(dataset.groupby('class').size())


# ==========================
# КРОК 2. Візуалізація
# ==========================

# Діаграми розмаху
dataset.plot(
    kind='box',
    subplots=True,
    layout=(2, 2),
    sharex=False,
    sharey=False
)
plt.show()

# Гістограми
dataset.hist()
plt.show()

# Матриця діаграм розсіювання
scatter_matrix(dataset)
plt.show()


# ==========================
# КРОК 3. Розбиття даних
# ==========================

array = dataset.values

X = array[:, 0:4]
y = array[:, 4]

X_train, X_validation, Y_train, Y_validation = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=1
)

print("\nНавчальна вибірка:", X_train.shape)
print("Тестова вибірка:", X_validation.shape)


# ==========================
# КРОК 4. Побудова моделей
# ==========================

models = []

models.append((
    'LR',
    LogisticRegression(
        solver='liblinear',
        multi_class='ovr'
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
    SVC(gamma='auto')
))

results = []
names_models = []

print("\nТочність алгоритмів:")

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
    names_models.append(name)

    print(
        '%s: %.4f (%.4f)'
        % (
            name,
            cv_results.mean(),
            cv_results.std()
        )
    )


# ==========================
# КРОК 5. Порівняння моделей
# ==========================

plt.figure(figsize=(8, 5))
plt.boxplot(results, labels=names_models)
plt.title('Порівняння алгоритмів')
plt.show()


# ==========================
# КРОК 6. Навчання SVM
# ==========================

model = SVC(gamma='auto')

model.fit(X_train, Y_train)

predictions = model.predict(X_validation)


# ==========================
# КРОК 7. Оцінка якості
# ==========================

print("\nAccuracy:")
print(accuracy_score(Y_validation, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(Y_validation, predictions))

print("\nClassification Report:")
print(classification_report(
    Y_validation,
    predictions
))


# ==========================
# КРОК 8. Прогноз
# ==========================

X_new = np.array([[5, 2.9, 1, 0.2]])

prediction = model.predict(X_new)

print("\nНова квітка:")
print(X_new)

print("\nПрогнозований клас:")
print(prediction)

print("\nНазва сорту:")
print(prediction[0])

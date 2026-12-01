from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / 'Rural_prices.csv', sep=';', decimal=',')
print(data.head())

x1 = data.drop('sale price', axis=1)
y1 = data['sale price']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(x1)

model = PCA()
results = model.fit(X_scaled)

plt.figure(figsize=(9, 5))
plt.plot(range(1, 12), results.explained_variance_, marker='o')
plt.xticks(range(1, 12))
plt.xlabel('Номер главной компоненты')
plt.ylabel('Собственное значение')
plt.title('График каменистой осыпи PCA')
plt.grid(True)
plt.tight_layout()
plt.show()

components = pd.DataFrame(results.components_, columns=x1.columns)
print('Коэффициенты главных компонент:')
print(components.round(3))

gnb = GaussianNB()
gnb.fit(X_scaled, y1)
pred = gnb.predict(X_scaled)
correct = confusion_matrix(y1, pred).trace()
print('Правильно классифицировано без PCA:', correct, 'из', len(y1))
print('Доля правильных ответов:', round(correct / len(y1) * 100, 2), '%')

predicted_correct = []
for i in range(1, 12):
    pca = PCA(n_components=i)
    Z = pca.fit_transform(X_scaled)
    model_nb = GaussianNB()
    model_nb.fit(Z, y1)
    prediction = model_nb.predict(Z)
    predicted_correct.append(confusion_matrix(y1, prediction).trace())

plt.figure(figsize=(9, 5))
plt.plot(range(1, 12), predicted_correct, marker='o')
plt.xticks(range(1, 12))
plt.xlabel('Количество главных компонент')
plt.ylabel('Количество правильных ответов')
plt.title('Качество классификации в зависимости от числа компонент')
plt.grid(True)
plt.tight_layout()
plt.show()

print('Результаты по количеству компонент:')
for i, count in enumerate(predicted_correct, 1):
    print(i, 'компонент:', count, 'из', len(y1))

#Самостоятельная

pca11 = PCA(n_components=11)
pca11.fit(X_scaled)

print('Объясненная дисперсия для 11 компонент:')
for i, value in enumerate(pca11.explained_variance_ratio_, 1):
    print(i, 'компонента:', f'{value:.2%}')

pca2 = PCA(n_components=2)
X_pca = pca2.fit_transform(X_scaled)

plt.figure(figsize=(9, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y1, cmap='viridis', s=25)
plt.colorbar(label='Цена продажи')
plt.xlabel('Первая главная компонента')
plt.ylabel('Вторая главная компонента')
plt.title('Результаты PCA для Rural_prices')
plt.tight_layout()
plt.show()

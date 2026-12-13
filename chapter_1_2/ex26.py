import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

numbers = load_digits()
print('Количество изображений:', len(numbers.images))
print('Размер одного изображения:', numbers.images[0].shape)

plt.figure(figsize=(4, 4))
plt.imshow(numbers.images[0], cmap='gray_r', interpolation='nearest')
plt.title('Первая цифра')
plt.axis('off')
plt.tight_layout()
plt.show()
print('Матрица первой цифры:')
print(numbers.images[0])

Y = numbers.target
n_samples = len(numbers.images)
X = numbers.images.reshape((n_samples, -1))
X_train, X_test, y_train, y_test = train_test_split(X, Y, random_state=0)

GB = GaussianNB()
fit = GB.fit(X_train, y_train)
predicted_unknown = fit.predict(X_test)

print('Матрица ошибок:')
print(confusion_matrix(y_test, predicted_unknown))
print('Accuracy:', round(accuracy_score(y_test, predicted_unknown), 4))
print(classification_report(y_test, predicted_unknown))

fig, axes = plt.subplots(1, 7, figsize=(15, 3))
for i, ax in enumerate(axes):
    ax.imshow(X_test[i].reshape(8, 8), cmap='gray_r', interpolation='nearest')
    ax.set_title(f'Прогноз: {predicted_unknown[i]}\nВерно: {y_test[i]}')
    ax.axis('off')
fig.tight_layout()
plt.show()

#Самостоятельная

fig, axes = plt.subplots(2, 5, figsize=(13, 6))
for digit, ax in enumerate(axes.flat):
    index = np.where(y_test == digit)[0][0]
    ax.imshow(X_test[index].reshape(8, 8), cmap='gray_r', interpolation='nearest')
    ax.set_title(f'Цифра: {digit} | Прогноз: {predicted_unknown[index]}')
    ax.axis('off')
fig.suptitle('Распознавание цифр от 0 до 9')
fig.tight_layout()
plt.show()

from pathlib import Path
import csv
import re
import zipfile
from collections import Counter

from natasha import Doc, Segmenter, NewsEmbedding, NewsNERTagger
from pymorphy3 import MorphAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

folder = Path(__file__).resolve().parent
segmenter = Segmenter()
ner_tagger = NewsNERTagger(NewsEmbedding())
morph = MorphAnalyzer()
stop_words = set((folder / 'stop_words_ru.txt').read_text(encoding='utf-8').split())


def clean_text(text):
    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_ner(ner_tagger)
    for span in sorted(doc.spans, key=lambda s: s.start, reverse=True):
        text = text[:span.start] + ' ' + text[span.stop:]
    words = re.findall(r'[а-яё]+', text.lower())
    lemmas = [morph.parse(word)[0].normal_form for word in words if word not in stop_words]
    return ' '.join(word for word in lemmas if word not in stop_words)


def load_csv(filename):
    with (folder / filename).open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file, delimiter=';'))
    return [row['text'] for row in rows], [row['category'] for row in rows]


def decode_text(data):
    for encoding in ('utf-8-sig', 'utf-8', 'cp1251'):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            pass
    return data.decode('utf-8', errors='replace')


def load_articles():
    data_dir = folder / 'Data'
    if data_dir.is_dir():
        paths = sorted(path for path in data_dir.rglob('*.txt') if path.is_file())
        if paths:
            return ([decode_text(path.read_bytes()) for path in paths],
                    [path.parent.name for path in paths], 'Data')
    data_zip = folder / 'Data.zip'
    if data_zip.is_file():
        with zipfile.ZipFile(data_zip) as archive:
            paths = [name for name in sorted(archive.namelist())
                     if name.lower().endswith('.txt') and not name.startswith('__MACOSX/')
                     and len(Path(name).parts) >= 2]
            if paths:
                return ([decode_text(archive.read(name)) for name in paths],
                        [Path(name).parent.name for name in paths], 'Data.zip')
    texts, labels = load_csv('Data_demo.csv')
    return texts, labels, 'Data_demo.csv (учебный набор, не оригинальный архив)'


def train_model(texts, labels):
    prepared = [clean_text(text) for text in texts]
    print('Число текстов по рубрикам:', dict(Counter(labels)))
    X_train, X_test, y_train, y_test = train_test_split(
        prepared, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = make_pipeline(
        TfidfVectorizer(sublinear_tf=True),
        KNeighborsClassifier(n_neighbors=4, metric='cosine', algorithm='brute')
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    print('Точность на тестовых данных:', round(accuracy_score(y_test, predicted), 4))
    print(classification_report(y_test, predicted, zero_division=0))
    names = sorted(set(labels))
    print('Матрица ошибок, порядок классов:', names)
    print(confusion_matrix(y_test, predicted, labels=names))
    return model


def fit_all(texts, labels):
    model = make_pipeline(
        TfidfVectorizer(sublinear_tf=True),
        KNeighborsClassifier(n_neighbors=4, metric='cosine', algorithm='brute')
    )
    model.fit([clean_text(text) for text in texts], labels)
    return model


if __name__ == '__main__':
    texts, labels, source = load_articles()
    print('Источник:', source)
    print('Количество статей:', len(texts))
    print('Рубрики:', sorted(set(labels)))
    model = train_model(texts, labels)
    example = 'Футбольная команда победила соперника, тренер похвалил игроков после матча.'
    print('Новый текст:', example)
    print('Предсказанная рубрика:', model.predict([clean_text(example)])[0])

    #Самостоятельная

    extra_texts, extra_labels = load_csv('Data_extra.csv')
    print('\nСамостоятельная работа: три новые категории')
    print('Количество текстов:', len(extra_texts))
    print('Категории:', sorted(set(extra_labels)))
    extra_model = train_model(extra_texts, extra_labels)
    example = 'Игроки обсуждают новую видеоигру, сюжет, обновление и игровой процесс.'
    print('Новый текст:', example)
    print('Предсказанная рубрика:', extra_model.predict([clean_text(example)])[0])
    print('Telegram-бот для этой модели: ex25_bot.py')

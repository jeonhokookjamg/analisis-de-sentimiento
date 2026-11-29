# -*- coding: utf-8 -*-
"""
Proyecto 1 — Análisis de sentimiento
====================================
Enseña a un modelo a decir si una reseña de cine es POSITIVA o NEGATIVA,
comparando dos enfoques (como plantea el tutorial de Rob Mulla):

  1) VADER  — un diccionario de palabras con puntaje (sin entrenar nada).
  2) TF-IDF + Regresión Logística — un modelo clásico de Machine Learning
     que SÍ aprende de ejemplos etiquetados.

Al final se comparan las exactitudes y se prueban frases propias.

Autor: José Ángel Maldonado Guzmán
Datos: corpus movie_reviews de NLTK (2,000 reseñas reales de IMDb).
"""

import random
import nltk
from nltk.corpus import movie_reviews
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------- datos
nltk.download("movie_reviews", quiet=True)

documentos = [(movie_reviews.raw(fid), cat)
              for cat in movie_reviews.categories()
              for fid in movie_reviews.fileids(cat)]
random.seed(42)
random.shuffle(documentos)

textos = [t for t, _ in documentos]
etiquetas = [1 if c == "pos" else 0 for _, c in documentos]  # pos=1, neg=0

CORTE = 1600  # 1,600 para entrenar/probar VADER, 400 de prueba final
X_train, y_train = textos[:CORTE], etiquetas[:CORTE]
X_test, y_test = textos[CORTE:], etiquetas[CORTE:]
print(f"Reseñas totales: {len(textos)}  |  entrenamiento: {len(X_train)}  |  prueba: {len(X_test)}")

# ------------------------------------------------------- enfoque 1: VADER
vader = SentimentIntensityAnalyzer()

def vader_predice(texto):
    return 1 if vader.polarity_scores(texto)["compound"] >= 0 else 0

vader_test = [vader_predice(t) for t in X_test]
acc_vader = accuracy_score(y_test, vader_test)
print(f"\n[VADER]            exactitud en prueba: {acc_vader:.3f}")

# --------------------------------------- enfoque 2: TF-IDF + Reg. Logística
vectorizador = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
Xtr = vectorizador.fit_transform(X_train)
Xte = vectorizador.transform(X_test)

modelo = LogisticRegression(max_iter=1000)
modelo.fit(Xtr, y_train)
ml_test = modelo.predict(Xte)
acc_ml = accuracy_score(y_test, ml_test)
print(f"[TF-IDF + LogReg]  exactitud en prueba: {acc_ml:.3f}")
print("\nReporte del modelo de Machine Learning:")
print(classification_report(y_test, ml_test, target_names=["negativa", "positiva"]))

# ------------------------------------------------------------- comparación
print("=" * 62)
print(f"COMPARACIÓN FINAL   VADER: {acc_vader:.1%}   |   ML clásico: {acc_ml:.1%}")
print("=" * 62)

# ---------------------------------------------------------- frases propias
frases = [
    "This movie was absolutely wonderful, I loved every minute of it",
    "A complete waste of time, boring and painfully slow",
    "The acting was great but the story made no sense at all",
    "One of the best films I have seen in years, highly recommended",
]
print("\nFrases de ejemplo:")
for f in frases:
    v = "positiva" if vader_predice(f) else "negativa"
    m = "positiva" if modelo.predict(vectorizador.transform([f]))[0] == 1 else "negativa"
    print(f"  - {f[:55]:55}  VADER: {v:8}  ML: {m}")

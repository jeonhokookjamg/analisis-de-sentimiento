# -*- coding: utf-8 -*-
"""
App pública — Análisis de sentimiento
======================================
Interfaz web del Proyecto 1: escribe una reseña de cine (en inglés) y dos
enfoques de análisis de sentimiento predicen si es positiva o negativa:

  1) VADER — diccionario de palabras con puntaje (no entrena).
  2) TF-IDF + Regresión Logística — modelo entrenado con 1,600 reseñas.

Autor: José Ángel Maldonado Guzmán
"""

import random

import nltk
import streamlit as st
from nltk.corpus import movie_reviews
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Análisis de sentimiento — JAMG", page_icon="🎬")


@st.cache_resource
def cargar_modelos():
    nltk.download("movie_reviews", quiet=True)
    documentos = [(movie_reviews.raw(fid), cat)
                  for cat in movie_reviews.categories()
                  for fid in movie_reviews.fileids(cat)]
    random.seed(42)
    random.shuffle(documentos)
    textos = [t for t, _ in documentos][:1600]
    etiquetas = [1 if c == "pos" else 0 for _, c in documentos][:1600]
    vectorizador = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
    X = vectorizador.fit_transform(textos)
    modelo = LogisticRegression(max_iter=1000)
    modelo.fit(X, etiquetas)
    return SentimentIntensityAnalyzer(), vectorizador, modelo


vader, vectorizador, modelo = cargar_modelos()

st.title("🎬 Análisis de sentimiento de reseñas de cine")
st.write(
    "Escribe una reseña **en inglés** y dos enfoques de Machine Learning "
    "dirán si es **positiva** o **negativa**: VADER (diccionario de palabras) "
    "y un modelo TF-IDF + Regresión Logística entrenado con 1,600 reseñas reales de IMDb."
)
st.caption("Exactitud medida en 400 reseñas de prueba: VADER 63.2% · Modelo ML 81.5%")

texto = st.text_area(
    "Tu reseña:",
    value="This is a great film in every way: wonderful acting, a beautiful story and excellent music. One of the most enjoyable movies of the year.",
    height=120,
)

if st.button("Analizar"):
    puntaje = vader.polarity_scores(texto)["compound"]
    v = "✅ Positiva" if puntaje >= 0 else "❌ Negativa"
    proba = modelo.predict_proba(vectorizador.transform([texto]))[0]
    m = "✅ Positiva" if proba[1] >= 0.5 else "❌ Negativa"
    confianza = max(proba) * 100

    col1, col2 = st.columns(2)
    col1.metric("VADER", v, f"puntaje {puntaje:+.2f}")
    col2.metric("Modelo ML", m, f"confianza {confianza:.0f}%")

st.divider()
st.caption("Proyecto de Machine Learning · Autor: José Ángel Maldonado Guzmán · "
           "Código abierto en GitHub: github.com/jeonhokookjamg/analisis-de-sentimiento")

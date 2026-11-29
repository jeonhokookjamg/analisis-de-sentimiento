# Proyecto 1 — Análisis de sentimiento

**Autor:** José Ángel Maldonado Guzmán
**Idea original del reto:** reel de @byscodes_ («3 proyectos de Machine Learning») — tutorial base de Rob Mulla en YouTube.

Un programa que aprende a decir si una reseña de cine es **positiva o negativa**,
comparando dos enfoques:

| Enfoque | Cómo funciona | ¿Entrena? |
|---|---|---|
| **VADER** | Diccionario de palabras con puntaje de sentimiento | No |
| **TF-IDF + Regresión Logística** | Convierte el texto en números (palabras importantes) y aprende de 1,600 reseñas etiquetadas | Sí |

**Datos:** corpus `movie_reviews` de NLTK — 2,000 reseñas reales de IMDb (1,000 positivas, 1,000 negativas).

## Cómo correrlo

```bash
pip install scikit-learn nltk vaderSentiment pandas
python analisis_sentimiento.py
```

La primera vez descarga solo el corpus de reseñas (≈4 MB).

## Lo que se aprende

- NLP básico: tokenización y representación de texto (TF-IDF, n-gramas).
- Qué es un modelo por reglas (VADER) frente a un modelo que aprende (ML).
- Cómo se evalúa un clasificador: exactitud, precisión, recall y F1.
- Por qué comparar enfoques importa más que quedarse con el primero.

## El reto: hazlo tuyo (así deja de ser copia y es TU proyecto)

1. ✅ Sigue el tutorial y corre esta base.
2. ⬜ **Rehazlo sin copiar**: escribe tu versión desde cero, con lo que entendiste.
3. ⬜ **Prueba otros algoritmos**: cambia la Regresión Logística por SVM o Naive Bayes y compara.
4. ⬜ **Mejora el modelo**: ajusta `max_features`, los n-gramas o el balance de clases.
5. ⬜ **El paso avanzado**: agrega un Transformer (RoBERTa, `cardiffnlp/twitter-roberta-base-sentiment`) con la librería `transformers` y súmalo a la comparación.
6. ⬜ **Tu toque propio**: adapta el proyecto al **español** (reseñas o comentarios en español) — la versión en español es lo que nadie más tendrá igual.
7. ⬜ Publícalo en **tu GitHub** con este README actualizado con TUS resultados.

## Estructura

```
01-analisis-sentimiento/
├── analisis_sentimiento.py   ← el programa (comentado paso a paso)
├── resultados.txt            ← salida real de la primera corrida
└── README.md                 ← este archivo
```

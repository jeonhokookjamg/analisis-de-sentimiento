# Proyecto 1 — Análisis de sentimiento

**Autor:** José Ángel Maldonado Guzmán
**▶ App pública (demo en vivo):** https://jeonhokookjamg.github.io/analisis-de-sentimiento/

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

## Resultados

Medidos sobre 400 reseñas de prueba que ningún enfoque vio en entrenamiento:

| Enfoque | Exactitud |
|---|---|
| VADER | 63.2 % |
| **TF-IDF + Regresión Logística** | **81.5 %** |

El modelo que aprende de ejemplos supera al diccionario fijo por 18 puntos:
aprender de datos reales funciona mejor que reglas escritas a mano.

## Lo que se aprende

- NLP básico: tokenización y representación de texto (TF-IDF, n-gramas).
- Qué es un modelo por reglas (VADER) frente a un modelo que aprende (ML).
- Cómo se evalúa un clasificador: exactitud, precisión, recall y F1.
- Por qué comparar enfoques importa más que quedarse con el primero.

## Estructura

```
01-analisis-sentimiento/
├── analisis_sentimiento.py   ← el programa (comentado paso a paso)
├── app.py                    ← la app pública en Streamlit
├── requirements.txt          ← dependencias de la app
├── resultados.txt            ← salida real de la primera corrida
└── README.md                 ← este archivo
```

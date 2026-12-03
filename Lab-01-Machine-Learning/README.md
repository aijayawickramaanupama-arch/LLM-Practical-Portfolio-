# Lab 01 — Classical Machine Learning for Sentiment Analysis

## Objective

Build and evaluate an end-to-end classical NLP classification pipeline to understand text preprocessing, Bag-of-Words feature extraction, linear classification models, and feature interpretability before moving to neural language models.

## Implementation Summary

- **Dataset:** UCI Sentiment Labelled Sentences (`sentiment+labelled+sentences.zip`) containing labelled positive (`1`) and negative (`0`) sentences.
- **Preprocessing & EDA:** Lowercasing, punctuation/non-alphabetic character removal, length comparison, class balance inspection, stopword filtering, and top-word / log-odds ratio analysis.
- **Vectorization & Splitting:** `CountVectorizer` Bag-of-Words representation with train/test split (`train_test_split`).
- **Models Evaluated:** `LogisticRegression`, `LinearSVC`, and baseline classifiers compared across evaluation metrics including F1-score.
- **Interpretability & Inference:** Inspected top positive/negative learned coefficients from Logistic Regression and implemented `predict_sentiment(sentence)` for custom inference.

## Contents

- `notebook/labsheet01original.ipynb` — Complete Jupyter notebook with preprocessing, EDA plots, model comparison, and custom sentence predictions.
- `screenshots/` — Execution and output screenshots captured during lab verification.

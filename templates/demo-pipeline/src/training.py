"""
training.py — Funções de treinamento para a Demo de Pipeline.

Gerado automaticamente. Suporta RandomForest e outros modelos sklearn.
"""
from __future__ import annotations

import time

import numpy as np


def treinar_modelo(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_type: str = "RandomForest",
    n_estimators: int = 100,
    max_depth=None,
    random_state: int = 42,
) -> tuple:
    """
    Treina um modelo de classificação.

    Args:
        X_train: Features de treino
        y_train: Labels de treino
        model_type: 'RandomForest' | 'LogisticRegression' | 'SVM'
        n_estimators: Número de árvores (RandomForest)
        max_depth: Profundidade máxima (None = sem limite)
        random_state: Semente para reprodutibilidade

    Returns:
        (modelo_treinado, tempo_de_treino_em_segundos)
    """
    inicio = time.time()

    if model_type == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier
        modelo = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_type == "LogisticRegression":
        from sklearn.linear_model import LogisticRegression
        modelo = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        )
    elif model_type == "SVM":
        from sklearn.svm import SVC
        modelo = SVC(probability=True, random_state=random_state)
    else:
        # Fallback: RandomForest
        from sklearn.ensemble import RandomForestClassifier
        modelo = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )

    modelo.fit(X_train, y_train)
    tempo = time.time() - inicio

    return modelo, tempo

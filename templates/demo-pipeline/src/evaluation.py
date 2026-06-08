"""
evaluation.py — Funções de avaliação para a Demo de Pipeline.

Gerado automaticamente.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def avaliar_modelo(
    modelo,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Optional[list] = None,
) -> tuple:
    """
    Avalia o modelo no conjunto de teste.

    Args:
        modelo: Modelo treinado
        X_test: Features de teste
        y_test: Labels verdadeiros
        class_names: Nomes das classes para o relatório

    Returns:
        (metricas_dict, confusion_matrix_array, classification_report_dict)
    """
    y_pred = modelo.predict(X_test)

    metricas = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
    }

    cm = confusion_matrix(y_test, y_pred)

    relatorio = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
    )

    return metricas, cm, relatorio

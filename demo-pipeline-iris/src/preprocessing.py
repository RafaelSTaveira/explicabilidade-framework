"""
preprocessing.py — Funções de pré-processamento para a Demo de Pipeline.

Gerado automaticamente. Funciona com StandardScaler, MinMaxScaler ou sem normalização.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


def aplicar_preprocessamento(
    df: pd.DataFrame,
    feature_columns: list,
    target_column: str,
    normalization: str = "StandardScaler",
) -> tuple:
    """
    Aplica pré-processamento nas features do DataFrame.

    - Imputa valores ausentes com a mediana (robusto a outliers)
    - Normaliza conforme o parâmetro 'normalization'
    - Codifica a coluna alvo se for string

    Args:
        df: DataFrame com os dados brutos
        feature_columns: Lista de colunas de features
        target_column: Nome da coluna alvo
        normalization: 'StandardScaler' | 'MinMaxScaler' | 'none'

    Returns:
        (X_normalizado, y_codificado, scaler_ou_None)
    """
    # Extrai features e alvo
    X = df[feature_columns].copy()
    y_raw = df[target_column].copy()

    # Imputação de valores ausentes (mediana)
    for col in X.columns:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].median())

    X = X.values  # converte para numpy array

    # Codificação do alvo se for string
    if y_raw.dtype == object:
        encoder = LabelEncoder()
        y = encoder.fit_transform(y_raw)
    else:
        y = y_raw.values

    # Normalização
    scaler = None
    if normalization == "StandardScaler":
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    elif normalization == "MinMaxScaler":
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X)
    # 'none' → sem normalização

    return X, y, scaler


def dividir_dados(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Divide os dados em treino e teste com estratificação.

    Args:
        X: Features normalizadas
        y: Labels
        test_size: Proporção do conjunto de teste (ex: 0.2 = 20%)
        random_state: Semente para reprodutibilidade

    Returns:
        (X_train, X_test, y_train, y_test)
    """
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,  # garante mesma proporção de classes em treino e teste
    )

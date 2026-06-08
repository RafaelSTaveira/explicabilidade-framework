"""
Snippet: Explicabilidade GLOBAL com SHAP
----------------------------------------
Gera um bar plot de importancia GLOBAL de features usando SHAP.

PERGUNTA QUE ESTE SNIPPET RESPONDE:
  "Quais features mais influenciam o modelo, em media,
   considerando todo o conjunto de dados de teste?"

METRICA EXIBIDA: mean(|SHAP value|)
  Para cada feature, calcula-se a media dos valores absolutos de SHAP
  sobre todas as amostras do teste. Quanto maior a barra, maior o impacto
  medio daquela feature nas predicoes do modelo.

IMPORTANTE:
  - Este snippet e de EXPLICABILIDADE GLOBAL.
  - Ele nao explica uma amostra especifica.
  - Para explicacoes locais (por amostra), use o snippet LIME.

COMPATIBILIDADE:
  Funciona com qualquer classificador tabular sklearn-compativel.
  Detecta automaticamente se o modelo e baseado em arvores
  (RandomForest, XGBoost, etc.) e escolhe o explainer mais adequado.

INSTALACAO:
  pip install shap matplotlib

EXEMPLO DE USO:
  from shap_explainer import explicar_globalmente_com_shap

  explicar_globalmente_com_shap(
      modelo=meu_modelo_treinado,
      X_test=X_test,
      feature_names=["idade", "renda", "score"],
      class_names=["negado", "aprovado"],
      pasta_saida="outputs"
  )
  # Saida: outputs/shap_global_barplot.png
"""

import shap
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional


def _unwrap(modelo):
    """Extrai o modelo real caso seja um wrapper (ex: _DataFrameWrapper)."""
    return getattr(modelo, '_modelo', modelo)


def _eh_pipeline(modelo) -> bool:
    return type(_unwrap(modelo)).__name__ == 'Pipeline'


def _eh_modelo_de_arvore(modelo) -> bool:
    """Detecta heuristicamente se o modelo e baseado em arvores."""
    real = _unwrap(modelo)
    nome = type(real).__name__.lower()
    if nome == 'pipeline':
        return _eh_modelo_de_arvore(real.steps[-1][1])
    return any(k in nome for k in ["forest", "tree", "boost", "xgb", "lgbm", "catboost"])


def explicar_globalmente_com_shap(
    modelo,
    X_test,
    feature_names: list,
    class_names: Optional[list] = None,
    pasta_saida: str = "outputs",
):
    """
    Gera bar plot de importancia GLOBAL de features usando SHAP.

    Calcula mean(|SHAP value|) para cada feature e exibe como bar plot.
    Representa o impacto medio absoluto de cada feature nas predicoes do modelo.

    Para problemas multiclasse, o grafico mostra barras agrupadas por classe,
    permitindo ver quais features importam mais para distinguir cada classe.

    Parametros:
        modelo       : classificador treinado (sklearn-compativel).
        X_test       : dados de teste a serem explicados (numpy array ou DataFrame).
        feature_names: lista com os nomes das features.
        class_names  : nomes das classes (opcional; melhora os rotulos no grafico).
        pasta_saida  : pasta onde o PNG sera salvo (criada automaticamente se nao existir).

    Retorna:
        shap_values: valores SHAP calculados para X_test.
    """
    Path(pasta_saida).mkdir(parents=True, exist_ok=True)

    if not _eh_pipeline(modelo) and _eh_modelo_de_arvore(modelo):
        print("  [SHAP] Modelo de arvore detectado -> usando TreeExplainer")
        print("         (metodo exato e rapido para Random Forest, XGBoost, etc.)")
        explainer = shap.TreeExplainer(_unwrap(modelo))
    else:
        if _eh_pipeline(modelo):
            print("  [SHAP] Pipeline sklearn detectado -> usando KernelExplainer (caixa-preta)")
        else:
            print("  [SHAP] Modelo nao-arvore detectado -> usando KernelExplainer")
        print("         (metodo generico; funciona com qualquer modelo, porem mais lento)")
        background = shap.sample(X_test, min(100, len(X_test)), random_state=42)
        predict_fn = lambda x: modelo.predict_proba(x)
        explainer = shap.KernelExplainer(predict_fn, background)

    print("  [SHAP] Calculando valores SHAP para todas as amostras do teste...")
    shap_values = explainer.shap_values(X_test)

    print("  [SHAP] Gerando bar plot de importancia global (mean |SHAP value|)...")
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=feature_names,
        class_names=class_names,
        plot_type="bar",
        show=False,
    )
    plt.tight_layout()

    caminho_png = str(Path(pasta_saida) / "shap_global_barplot.png")
    plt.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  [SHAP] Bar plot salvo em: {caminho_png}")

    return shap_values

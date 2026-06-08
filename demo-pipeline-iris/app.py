"""
Pipeline Completo — Classificação de Espécies de Iris
Mostra o código executado em cada etapa ao lado do resultado gerado.

Gerado automaticamente pelo HAILab Explicabilidade Framework.
Autor: Seu Nome — HAILab - Universidade Federal de Goiás
Repositório: https://gitlab.com/hailab
"""
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÕES  ←  geradas a partir do config.yaml
# ═══════════════════════════════════════════════════════════════════════════════
TITULO        = "Classificação de Espécies de Iris"
DESCRICAO     = "Classificação de flores Iris em três espécies (setosa, versicolor, virginica) usando Random Forest com explicabilidade SHAP e LIME."
AUTOR         = "Seu Nome"
INSTITUICAO   = "HAILab - Universidade Federal de Goiás"
GITLAB        = "https://gitlab.com/hailab"
FEATURE_NAMES = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
CLASS_NAMES   = ['setosa', 'versicolor', 'virginica']
TARGET_COLUMN = "target"
TEST_SIZE     = 0.2
RANDOM_STATE  = 42
N_ESTIMATORS  = 100
MAX_DEPTH     = None
NORMALIZATION = "StandardScaler"
# ═══════════════════════════════════════════════════════════════════════════════

DADOS_PATH = ROOT / "data" / "dados_brutos.csv"

# ─── Configuração da Página ───────────────────────────────────────────────────

st.set_page_config(
    page_title=f"Pipeline — {TITULO}",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .etapa {
        background: #f8f9fa;
        border-left: 4px solid #1a3a5c;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.5rem;
    }
    .etapa-titulo {
        font-size: 1.15rem;
        font-weight: 700;
        color: #1a3a5c;
        margin-bottom: 0.8rem;
    }
    .resultado-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin: 0.8rem 0 0.3rem 0;
    }
    .codigo-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #1565c0;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(f"### {TITULO}")
    st.caption(f"{AUTOR} · {INSTITUICAO}")
    st.markdown("---")
    st.markdown("**Configuração**")
    st.json({
        "Modelo": "RandomForest",
        "n_estimators": N_ESTIMATORS,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "normalização": NORMALIZATION,
    }, expanded=False)
    st.markdown("---")
    st.markdown("**Etapas**")
    st.markdown("""
    1. Carregamento dos Dados
    2. Pré-processamento
    3. Divisão Treino / Teste
    4. Treinamento
    5. Avaliação
    6. Explicabilidade (SHAP)
    """)
    if GITLAB and GITLAB != "#":
        st.markdown("---")
        st.markdown(f"[🔗 Repositório GitLab]({GITLAB})")
    st.caption("Gerado com HAILab Framework")


# ─── Header ───────────────────────────────────────────────────────────────────

st.markdown(f"# 🔬 {TITULO}")
st.markdown(f"**{DESCRICAO}**")
st.caption(f"{AUTOR} · {INSTITUICAO}")
st.info(
    "Este app mostra o **código exato** executado em cada etapa do pipeline, "
    "ao lado do resultado gerado. Tudo roda automaticamente ao abrir a página."
)
st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# ETAPA 1 — CARREGAMENTO DOS DADOS
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="etapa-titulo">📁 Etapa 1 — Carregamento dos Dados</div>', unsafe_allow_html=True)

col_cod, col_res = st.columns([1, 1])

with col_cod:
    st.markdown('<div class="codigo-label">Código</div>', unsafe_allow_html=True)
    st.code(f"""\
import pandas as pd

df = pd.read_csv("dados_brutos.csv")

print(df.shape)
print(df["{TARGET_COLUMN}"].value_counts())
""", language="python")

with col_res:
    st.markdown('<div class="resultado-label">Resultado</div>', unsafe_allow_html=True)
    df = pd.read_csv(DADOS_PATH)
    st.write(f"**Shape:** {df.shape[0]} amostras × {df.shape[1]} colunas")

    contagem = df[TARGET_COLUMN].value_counts().sort_index()
    if CLASS_NAMES:
        rotulos = [CLASS_NAMES[i] if i < len(CLASS_NAMES) else str(i) for i in contagem.index]
        contagem.index = rotulos
    st.write("**Distribuição das classes:**")
    st.dataframe(contagem.rename("quantidade"), use_container_width=True)

st.markdown("**Prévia dos dados:**")
st.dataframe(df.head(8), use_container_width=True)
st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# ETAPA 2 — PRÉ-PROCESSAMENTO
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="etapa-titulo">⚙️ Etapa 2 — Pré-processamento</div>', unsafe_allow_html=True)

col_cod, col_res = st.columns([1, 1])

with col_cod:
    st.markdown('<div class="codigo-label">Código</div>', unsafe_allow_html=True)
    st.code(f"""\
from sklearn.preprocessing import {NORMALIZATION}
import numpy as np

X = df[{FEATURE_NAMES}].values
y = df["{TARGET_COLUMN}"].values

scaler = {NORMALIZATION}()
X_scaled = scaler.fit_transform(X)
""", language="python")

with col_res:
    st.markdown('<div class="resultado-label">Resultado</div>', unsafe_allow_html=True)

    from sklearn.preprocessing import StandardScaler, MinMaxScaler

    X_raw = df[FEATURE_NAMES].values
    y = df[TARGET_COLUMN].values

    if NORMALIZATION == "StandardScaler":
        scaler = StandardScaler()
    elif NORMALIZATION == "MinMaxScaler":
        scaler = MinMaxScaler()
    else:
        scaler = None

    X = scaler.fit_transform(X_raw) if scaler else X_raw

    df_antes = pd.DataFrame(X_raw[:4], columns=FEATURE_NAMES).round(3)
    df_depois = pd.DataFrame(X[:4], columns=FEATURE_NAMES).round(3)

    st.write(f"**{NORMALIZATION} aplicado:**")
    st.write("Antes (4 primeiras linhas):")
    st.dataframe(df_antes, use_container_width=True)
    st.write("Depois:")
    st.dataframe(df_depois, use_container_width=True)

st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# ETAPA 3 — DIVISÃO TREINO / TESTE
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="etapa-titulo">✂️ Etapa 3 — Divisão Treino / Teste</div>', unsafe_allow_html=True)

col_cod, col_res = st.columns([1, 1])

with col_cod:
    st.markdown('<div class="codigo-label">Código</div>', unsafe_allow_html=True)
    st.code(f"""\
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size={TEST_SIZE},
    random_state={RANDOM_STATE},
    stratify=y,   # proporção igual de classes
)

print(f"Treino: {{len(X_train)}} amostras")
print(f"Teste:  {{len(X_test)}} amostras")
""", language="python")

with col_res:
    st.markdown('<div class="resultado-label">Resultado</div>', unsafe_allow_html=True)

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Total", len(X))
    c2.metric("Treino", len(X_train), delta=f"{(1-TEST_SIZE)*100:.0f}%")
    c3.metric("Teste", len(X_test), delta=f"{TEST_SIZE*100:.0f}%")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 2.5))
    nomes = CLASS_NAMES if CLASS_NAMES else [str(i) for i in np.unique(y)]
    for ax, y_split, titulo in [(ax1, y_train, "Treino"), (ax2, y_test, "Teste")]:
        vals, counts = np.unique(y_split, return_counts=True)
        rotulos = [nomes[v] if v < len(nomes) else str(v) for v in vals]
        ax.bar(rotulos, counts, color="#1565C0", alpha=0.8, edgecolor="white")
        ax.set_title(titulo, fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# ETAPA 4 — TREINAMENTO
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="etapa-titulo">🤖 Etapa 4 — Treinamento do Modelo</div>', unsafe_allow_html=True)

col_cod, col_res = st.columns([1, 1])

with col_cod:
    st.markdown('<div class="codigo-label">Código</div>', unsafe_allow_html=True)
    st.code(f"""\
from sklearn.ensemble import RandomForestClassifier

modelo = RandomForestClassifier(
    n_estimators={N_ESTIMATORS},
    max_depth={MAX_DEPTH},
    random_state={RANDOM_STATE},
)

modelo.fit(X_train, y_train)

acc_treino = modelo.score(X_train, y_train)
print(f"Acurácia treino: {{acc_treino:.1%}}")
""", language="python")

with col_res:
    st.markdown('<div class="resultado-label">Resultado</div>', unsafe_allow_html=True)

    import time
    from sklearn.ensemble import RandomForestClassifier

    t0 = time.time()
    modelo = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    modelo.fit(X_train, y_train)
    tempo = time.time() - t0

    acc_treino = modelo.score(X_train, y_train)

    c1, c2 = st.columns(2)
    c1.metric("Acurácia (treino)", f"{acc_treino:.1%}")
    c2.metric("Tempo de treino", f"{tempo:.2f}s")

    if hasattr(modelo, "feature_importances_"):
        st.write("**Importância das features (do modelo):**")
        idx = np.argsort(modelo.feature_importances_)
        fig, ax = plt.subplots(figsize=(5, 2.5))
        ax.barh(
            [FEATURE_NAMES[i] for i in idx],
            modelo.feature_importances_[idx],
            color="#1565C0", alpha=0.85,
        )
        ax.set_xlabel("Importância", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# ETAPA 5 — AVALIAÇÃO
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="etapa-titulo">📈 Etapa 5 — Avaliação no Conjunto de Teste</div>', unsafe_allow_html=True)

col_cod, col_res = st.columns([1, 1])

with col_cod:
    st.markdown('<div class="codigo-label">Código</div>', unsafe_allow_html=True)
    st.code("""\
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

y_pred = modelo.predict(X_test)

acc   = accuracy_score(y_test, y_pred)
f1    = f1_score(y_test, y_pred, average="macro")
cm    = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Acurácia: {acc:.1%}")
print(f"F1 Macro: {f1:.1%}")
""", language="python")

with col_res:
    st.markdown('<div class="resultado-label">Resultado</div>', unsafe_allow_html=True)

    from sklearn.metrics import (
        accuracy_score, f1_score, confusion_matrix, classification_report
    )

    y_pred = modelo.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="macro")
    cm   = confusion_matrix(y_test, y_pred)

    c1, c2 = st.columns(2)
    c1.metric("Acurácia (teste)", f"{acc:.1%}")
    c2.metric("F1 Macro", f"{f1:.1%}")

    try:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(4, 3.5))
        rotulos = CLASS_NAMES if CLASS_NAMES else list(range(len(cm)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=rotulos, yticklabels=rotulos, ax=ax)
        ax.set_xlabel("Predito", fontsize=9)
        ax.set_ylabel("Real", fontsize=9)
        ax.set_title("Matriz de Confusão", fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()
    except ImportError:
        st.dataframe(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES))

st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# ETAPA 6 — EXPLICABILIDADE (SHAP)
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="etapa-titulo">🔍 Etapa 6 — Explicabilidade Global com SHAP</div>', unsafe_allow_html=True)

col_cod, col_res = st.columns([1, 1])

with col_cod:
    st.markdown('<div class="codigo-label">Código</div>', unsafe_allow_html=True)
    st.code("""\
from snippets.shap_explainer import (
    explicar_globalmente_com_shap
)

shap_values = explicar_globalmente_com_shap(
    modelo=modelo,
    X_test=X_test,
    feature_names=FEATURE_NAMES,
    class_names=CLASS_NAMES,
    pasta_saida="temp_outputs",
)
# Saída: temp_outputs/shap_global_barplot.png
""", language="python")

with col_res:
    st.markdown('<div class="resultado-label">Resultado</div>', unsafe_allow_html=True)

    pasta_temp = ROOT / "temp_outputs"
    pasta_temp.mkdir(exist_ok=True)

    with st.spinner("Calculando SHAP..."):
        try:
            from snippets.shap_explainer import explicar_globalmente_com_shap

            explicar_globalmente_com_shap(
                modelo=modelo,
                X_test=X_test,
                feature_names=FEATURE_NAMES,
                class_names=CLASS_NAMES if CLASS_NAMES else None,
                pasta_saida=str(pasta_temp),
            )
            caminho_png = pasta_temp / "shap_global_barplot.png"
            if caminho_png.exists():
                st.image(str(caminho_png), caption="Importância Global — SHAP Bar Plot")
        except Exception as e:
            st.error(f"Erro ao calcular SHAP: {e}")

st.markdown("---")


# ─── Rodapé ───────────────────────────────────────────────────────────────────

st.markdown(f"""
**Pipeline completo executado.**
Modelo: RandomForest · n_estimators={N_ESTIMATORS} · test_size={TEST_SIZE} · random_state={RANDOM_STATE}
Acurácia final: **{acc:.1%}** · F1 Macro: **{f1:.1%}**
""")

if GITLAB and GITLAB != "#":
    st.markdown(f"[Ver código-fonte completo no GitLab →]({GITLAB})")

st.caption(f"Gerado com HAILab Explicabilidade Framework · {INSTITUICAO}")

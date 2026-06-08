"""
Demo de Explicabilidade — Classificação de Espécies de Iris
Classificação de flores Iris em três espécies (setosa, versicolor, virginica) usando Random Forest com explicabilidade SHAP e LIME.

Gerado automaticamente pelo HAILab Explicabilidade Framework.
Autor: Seu Nome — HAILab - Universidade Federal de Goiás
Repositório: https://gitlab.com/hailab
"""
# ─── ESTE ARQUIVO FOI GERADO AUTOMATICAMENTE ──────────────────────────────────
# NÃO edite os valores de configuração manualmente.
# Para alterar, edite seu config.yaml e regenere com:
#   python scripts/gerar_demo_explicabilidade.py seu_config.yaml

import pickle
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

# Adiciona snippets/ ao path (estão na mesma pasta que este app.py)
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "snippets"))

from shap_explainer import explicar_globalmente_com_shap    # noqa: E402
from lime_explainer import explicar_localmente_com_lime     # noqa: E402

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÕES DO PROJETO  ←  Geradas a partir do config.yaml
# ═══════════════════════════════════════════════════════════════════════════════
TITULO       = "Classificação de Espécies de Iris"
DESCRICAO    = "Classificação de flores Iris em três espécies (setosa, versicolor, virginica) usando Random Forest com explicabilidade SHAP e LIME."
AUTOR        = "Seu Nome"
INSTITUICAO  = "HAILab - Universidade Federal de Goiás"
GITLAB       = "https://gitlab.com/hailab"
FEATURE_NAMES = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']   # lista de nomes das features
CLASS_NAMES   = ['setosa', 'versicolor', 'virginica']     # lista de nomes das classes
TARGET_COLUMN = "target" # nome da coluna alvo no CSV
# ═══════════════════════════════════════════════════════════════════════════════

# Caminhos dos arquivos (relativos à pasta do app.py)
MODELO_PATH  = ROOT / "modelo.pkl"
DADOS_PATH   = ROOT / "data" / "sample_data.csv"

# Pasta temporária para salvar plots (usada pelos snippets)
PASTA_TEMP   = ROOT / "temp_outputs"
PASTA_TEMP.mkdir(exist_ok=True)


# ─── Configuração da Página ───────────────────────────────────────────────────

st.set_page_config(
    page_title=f"Explicabilidade — {TITULO}",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .titulo-principal { font-size: 2rem; font-weight: 700; color: #1a3a5c; }
    .subtitulo { font-size: 1rem; color: #555; margin-bottom: 1rem; }
    .caixa-predicao {
        background: #f0f4ff; border-radius: 10px;
        padding: 1.2rem; text-align: center;
    }
    hr.divisor { border-top: 2px solid #e0e0e0; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)


# ─── Carregamento de Recursos ─────────────────────────────────────────────────

@st.cache_resource(show_spinner="Carregando modelo...")
def carregar_modelo():
    """Carrega o modelo treinado do arquivo modelo.pkl."""
    if not MODELO_PATH.exists():
        st.error(f"Arquivo modelo.pkl não encontrado em: {MODELO_PATH}")
        st.stop()
    with open(MODELO_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner="Carregando dados...")
def carregar_dados() -> pd.DataFrame:
    """Carrega o CSV de exemplo."""
    if not DADOS_PATH.exists():
        st.error(f"Arquivo de dados não encontrado em: {DADOS_PATH}")
        st.stop()
    return pd.read_csv(DADOS_PATH)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

def renderizar_sidebar() -> tuple:
    """
    Monta a barra lateral com informações do projeto e controles.
    Retorna: (fonte_dados, indice_amostra)
    """
    with st.sidebar:
        st.markdown(f"### {INSTITUICAO}")
        st.caption("Demo de Explicabilidade de ML")
        st.markdown("---")

        # Informações do projeto
        with st.expander("📖 Sobre o Projeto", expanded=True):
            st.markdown(f"""
            **{TITULO}**

            {DESCRICAO}

            **Autor:** {AUTOR}
            **Instituição:** {INSTITUICAO}
            """)
            if GITLAB and GITLAB != "#":
                st.markdown(f"[🔗 Repositório GitLab]({GITLAB})")

        st.markdown("---")

        # Fonte dos dados
        st.markdown("### Fonte dos Dados")
        fonte = st.radio(
            "Escolha:",
            ["📊 Dados de exemplo (pré-carregados)", "📁 Upload de CSV próprio"],
            help="Use 'dados de exemplo' para testar rapidamente."
        )

        st.markdown("---")
        st.caption("Gerado com HAILab Explicabilidade Framework")

    return fonte


# ─── Seção Principal ──────────────────────────────────────────────────────────

def renderizar_dados_e_amostra(df: pd.DataFrame, fonte: str) -> tuple:
    """
    Mostra os dados e permite selecionar/ajustar uma amostra.
    Retorna: (df_ativo, indice_amostra, array_amostra)
    """
    st.markdown("## 1 — Dados e Seleção de Amostra")

    # Upload de CSV próprio
    if "Upload" in fonte:
        arquivo = st.file_uploader(
            "Faça upload de um CSV com as mesmas features do modelo",
            type=["csv"],
            help=f"Colunas esperadas: {', '.join(FEATURE_NAMES)}"
        )
        if arquivo:
            try:
                df_upload = pd.read_csv(arquivo)
                colunas_encontradas = [c for c in FEATURE_NAMES if c in df_upload.columns]
                if len(colunas_encontradas) == len(FEATURE_NAMES):
                    df = df_upload
                    st.success(f"Arquivo carregado: {len(df)} amostras.")
                else:
                    st.error(
                        f"Colunas esperadas: {FEATURE_NAMES}\n"
                        f"Encontradas: {list(df_upload.columns)}"
                    )
            except Exception as e:
                st.error(f"Erro ao ler arquivo: {e}")

    col_tabela, col_seletor = st.columns([3, 1])

    with col_tabela:
        st.markdown("**Prévia dos Dados**")
        st.dataframe(
            df[FEATURE_NAMES].head(20).style
              .background_gradient(cmap="Blues", axis=0)
              .format("{:.3f}"),
            use_container_width=True,
            height=260,
        )
        st.caption(f"Exibindo 20 de {len(df)} amostras disponíveis")

    with col_seletor:
        st.markdown("**Selecionar Amostra**")
        st.caption("Esta amostra será usada na explicação LIME")
        indice = st.number_input(
            f"Índice (0 a {len(df)-1})",
            min_value=0, max_value=len(df) - 1, value=0, step=1,
        )

        st.markdown("---")
        st.markdown("**Valores da Amostra:**")
        amostra = df[FEATURE_NAMES].iloc[indice]
        for nome, valor in amostra.items():
            st.metric(label=nome, value=f"{valor:.3f}")

    return df, int(indice), df[FEATURE_NAMES].values


# ─── Predição ─────────────────────────────────────────────────────────────────

def renderizar_predicao(modelo, X: np.ndarray, indice: int) -> None:
    """Mostra a predição do modelo para a amostra selecionada."""
    st.markdown("## 2 — Predição do Modelo")

    amostra = X[indice].reshape(1, -1)
    probabilidades = modelo.predict_proba(amostra)[0]
    classe_predita = int(np.argmax(probabilidades))
    confianca = probabilidades[classe_predita]

    nome_classe = CLASS_NAMES[classe_predita] if CLASS_NAMES else str(classe_predita)
    entropia = float(-np.sum(probabilidades * np.log(probabilidades + 1e-10)))

    c1, c2, c3 = st.columns(3)
    c1.metric("Classe Predita", nome_classe)
    c2.metric("Confiança", f"{confianca:.1%}")
    c3.metric("Entropia", f"{entropia:.3f}", help="0 = certeza total. Maior = mais incerto.")

    # Gráfico de probabilidades
    fig, ax = plt.subplots(figsize=(9, 2.5))
    cores = ["#1565C0" if i == classe_predita else "#90CAF9" for i in range(len(probabilidades))]
    nomes = CLASS_NAMES if CLASS_NAMES else [str(i) for i in range(len(probabilidades))]
    barras = ax.barh(nomes, probabilidades, color=cores, edgecolor="white", height=0.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Probabilidade", fontsize=10)
    ax.set_title("Distribuição de Probabilidade por Classe", fontsize=11, fontweight="bold")
    for barra, p in zip(barras, probabilidades):
        ax.text(
            min(p + 0.01, 0.97), barra.get_y() + barra.get_height() / 2,
            f"{p:.1%}", va="center", fontsize=10, fontweight="bold",
        )
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ─── Aba SHAP ─────────────────────────────────────────────────────────────────

def renderizar_aba_shap(modelo, X: np.ndarray) -> None:
    """Conteúdo da aba de Explicabilidade Global (SHAP)."""
    st.markdown("### Explicabilidade GLOBAL com SHAP")
    st.info(
        "**SHAP** responde: *'Qual feature mais influencia o modelo, em média, "
        "considerando todo o conjunto de dados?'*  \n"
        "Usa a teoria dos jogos cooperativos para atribuir importância de forma justa."
    )

    if st.button("▶ Calcular Explicações SHAP", type="primary", key="btn_shap"):
        with st.spinner("Calculando valores SHAP... (pode levar alguns segundos)"):
            try:
                # Chama o snippet original — salva o PNG em PASTA_TEMP
                shap_values = explicar_globalmente_com_shap(
                    modelo=modelo,
                    X_test=X,
                    feature_names=FEATURE_NAMES,
                    class_names=CLASS_NAMES if CLASS_NAMES else None,
                    pasta_saida=str(PASTA_TEMP),
                )

                # Exibe o PNG gerado pelo snippet
                caminho_png = PASTA_TEMP / "shap_global_barplot.png"
                if caminho_png.exists():
                    st.image(str(caminho_png), caption="Importância Global de Features (SHAP Bar Plot)")
                else:
                    st.warning("Gráfico não encontrado. Verifique a pasta temp_outputs/.")

                # Mostra os valores SHAP em tabela
                st.markdown("#### Valores de Importância Numéricos")
                # Reduz para 1D independente do formato retornado pelo SHAP
                # (lista de arrays, array 2D ou array 3D)
                arr = np.abs(np.array(shap_values))
                while arr.ndim > 1:
                    arr = arr.mean(axis=0)
                importancias = arr.flatten()

                df_shap = pd.DataFrame({
                    "Feature": FEATURE_NAMES,
                    "Importância SHAP (média |valor|)": importancias,
                }).sort_values("Importância SHAP (média |valor|)", ascending=False)

                st.dataframe(
                    df_shap.style
                      .background_gradient(subset=["Importância SHAP (média |valor|)"], cmap="YlOrRd")
                      .format({"Importância SHAP (média |valor|)": "{:.4f}"}),
                    use_container_width=True,
                )

                st.success("SHAP calculado com sucesso!")

            except Exception as e:
                st.error(f"Erro ao calcular SHAP: {e}")
                import traceback
                with st.expander("Detalhes do erro"):
                    st.code(traceback.format_exc())
    else:
        st.caption("Clique no botão acima para calcular e exibir as explicações SHAP.")


# ─── Aba LIME ─────────────────────────────────────────────────────────────────

def renderizar_aba_lime(modelo, X_train: np.ndarray, X_test: np.ndarray, indice: int) -> None:
    """Conteúdo da aba de Explicabilidade Local (LIME)."""
    st.markdown(f"### Explicabilidade LOCAL com LIME — Amostra #{indice}")
    st.info(
        "**LIME** responde: *'Por que o modelo classificou ESTA amostra específica dessa forma?'*  \n"
        "Cria uma aproximação linear ao redor da amostra para identificar as features decisivas."
    )

    if st.button(f"▶ Calcular Explicação LIME para Amostra #{indice}", type="primary", key=f"btn_lime_{indice}"):
        with st.spinner(f"Calculando LIME para amostra {indice}..."):
            try:
                # Chama o snippet original — salva HTML em PASTA_TEMP e printa no console
                exp = explicar_localmente_com_lime(
                    modelo=modelo,
                    X_train=X_train,
                    X_test=X_test,
                    feature_names=FEATURE_NAMES,
                    class_names=CLASS_NAMES if CLASS_NAMES else None,
                    indice_exemplo=indice,
                    pasta_saida=str(PASTA_TEMP),
                )

                # Exibe o HTML interativo gerado pelo snippet
                caminho_html = PASTA_TEMP / "lime_local_explicacao.html"
                if caminho_html.exists():
                    html_conteudo = caminho_html.read_text(encoding="utf-8")
                    st.markdown("#### Visualização Interativa LIME")
                    st.components.v1.html(html_conteudo, height=450, scrolling=True)
                else:
                    st.warning("HTML do LIME não encontrado.")

                # Tabela com pesos das features
                classe_explicada = exp.available_labels()[0]
                regras = exp.as_list(label=classe_explicada)

                if regras:
                    st.markdown("#### Contribuições por Feature")
                    df_lime = pd.DataFrame(regras, columns=["Condição da Feature", "Peso"])
                    df_lime["Direção"] = df_lime["Peso"].apply(
                        lambda p: "✅ Favorece a classe" if p > 0 else "❌ Penaliza a classe"
                    )
                    df_lime["Peso"] = df_lime["Peso"].round(4)
                    st.dataframe(df_lime, use_container_width=True)

                    st.caption(
                        "Peso positivo = a feature EMPURROU o modelo para esta classe.  \n"
                        "Peso negativo = a feature AFASTOU o modelo desta classe."
                    )

                st.success("LIME calculado com sucesso!")

            except Exception as e:
                st.error(f"Erro ao calcular LIME: {e}")
                import traceback
                with st.expander("Detalhes do erro"):
                    st.code(traceback.format_exc())
    else:
        st.caption("Clique no botão acima para gerar a explicação LIME para a amostra selecionada.")


# ─── Rodapé ───────────────────────────────────────────────────────────────────

def renderizar_rodape() -> None:
    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Sobre esta Demo")
        st.markdown(f"""
        Gerada automaticamente pelo **HAILab Explicabilidade Framework**.

        **Projeto:** {TITULO}
        **Autor:** {AUTOR}
        **Instituição:** {INSTITUICAO}
        """)
        if GITLAB and GITLAB != "#":
            st.markdown(f"[Ver código completo no GitLab]({GITLAB})")

    with c2:
        st.markdown("#### Referências")
        st.markdown("""
        - Lundberg & Lee (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
        - Ribeiro et al. (2016). *"Why Should I Trust You?"*. KDD.
        """)

    st.caption(f"HAILab · {INSTITUICAO} · Demo gerada automaticamente")


# ─── Entry Point ──────────────────────────────────────────────────────────────

def main():
    # Carrega recursos
    modelo = carregar_modelo()
    df = carregar_dados()

    # Sidebar → retorna configurações do usuário
    fonte = renderizar_sidebar()

    # Header
    st.markdown(f'<div class="titulo-principal">🔍 {TITULO}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="subtitulo">{DESCRICAO} · {INSTITUICAO}</div>', unsafe_allow_html=True)
    st.markdown("<hr class='divisor'>", unsafe_allow_html=True)

    # Seções principais
    df, indice, X = renderizar_dados_e_amostra(df, fonte)

    st.markdown("<hr class='divisor'>", unsafe_allow_html=True)
    renderizar_predicao(modelo, X, indice)

    st.markdown("<hr class='divisor'>", unsafe_allow_html=True)
    st.markdown("## 3 — Explicabilidade")

    aba_shap, aba_lime = st.tabs(["📊 SHAP — Visão Global", "🔬 LIME — Visão Local"])

    with aba_shap:
        renderizar_aba_shap(modelo, X)

    with aba_lime:
        renderizar_aba_lime(modelo, X, X, indice)

    renderizar_rodape()


if __name__ == "__main__":
    main()

"""
gerar_demo_explicabilidade.py
─────────────────────────────
Script que lê um config.yaml e gera uma pasta de demo de explicabilidade
pronta para rodar localmente e fazer deploy no Hugging Face Spaces.

USO:
    python scripts/gerar_demo_explicabilidade.py examples/config_iris.yaml
    python scripts/gerar_demo_explicabilidade.py meu_projeto/config.yaml

O QUE ESTE SCRIPT FAZ:
    1. Lê e valida o config.yaml
    2. Cria a pasta de saída: demo-explicabilidade-[nome-do-projeto]/
    3. Gera o app.py a partir do template (com placeholders substituídos)
    4. Copia o modelo.pkl
    5. Copia os snippets SHAP e LIME
    6. Gera um CSV de amostra (50 primeiras linhas do dataset)
    7. Imprime instruções de deploy no Hugging Face

ESTRUTURA GERADA:
    demo-explicabilidade-[nome]/
    ├── app.py                ← Streamlit pronto para rodar
    ├── requirements.txt
    ├── README.md             ← Com metadata para Hugging Face Spaces
    ├── .gitignore
    ├── modelo.pkl            ← Copiado do caminho no config
    ├── snippets/
    │   ├── __init__.py
    │   ├── shap_explainer.py ← Snippet original do GitLab
    │   └── lime_explainer.py ← Snippet original do GitLab
    └── data/
        └── sample_data.csv   ← 50 primeiras linhas do dataset
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Garante que scripts/ seja encontrado ao importar utils
SCRIPTS_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS_DIR))

from utils import (
    carregar_config,
    construir_substituicoes,
    copiar_snippets,
    criar_arquivo_do_template,
    gerar_sample_csv,
    imprimir_instrucoes_deploy,
    info,
    aviso,
    erro,
    validar_config_demo_explicabilidade,
    _get_nested,
)

# Raiz do framework (pasta explicabilidade-framework/)
FRAMEWORK_ROOT = SCRIPTS_DIR.parent
TEMPLATE_DIR = FRAMEWORK_ROOT / "templates" / "demo-explicabilidade"


def gerar_demo(caminho_config: str) -> None:
    """Orquestra a geração completa da demo de explicabilidade."""

    # ─── Passo 1: Lê e valida o config ───────────────────────────────────────
    print("\nLendo configuração...")
    config = carregar_config(caminho_config)
    validar_config_demo_explicabilidade(config)

    nome = _get_nested(config, "project", "name", default="projeto")
    print(f"  Projeto: {_get_nested(config, 'project', 'title', default='')}")
    print(f"  Nome interno: {nome}")

    # ─── Passo 2: Cria pasta de saída ─────────────────────────────────────────
    # A pasta é criada no diretório onde o script foi chamado (não no framework)
    pasta_saida = Path.cwd() / f"demo-explicabilidade-{nome}"

    if pasta_saida.exists():
        aviso(f"Pasta já existe: {pasta_saida}")
        resposta = input("  Sobrescrever? [s/N]: ").strip().lower()
        if resposta != "s":
            print("  Operação cancelada.")
            return
        shutil.rmtree(pasta_saida)

    pasta_saida.mkdir(parents=True)
    (pasta_saida / "data").mkdir()
    print(f"\nPasta de saída criada: {pasta_saida}")

    # ─── Passo 3: Substitui placeholders e gera os arquivos de texto ──────────
    substituicoes = construir_substituicoes(config)

    print("\nGerando arquivos da demo...")

    # app.py
    criar_arquivo_do_template(
        template_path=TEMPLATE_DIR / "app.py.template",
        output_path=pasta_saida / "app.py",
        substituicoes=substituicoes,
    )

    # requirements.txt
    criar_arquivo_do_template(
        template_path=TEMPLATE_DIR / "requirements.txt.template",
        output_path=pasta_saida / "requirements.txt",
        substituicoes=substituicoes,
    )

    # README.md
    criar_arquivo_do_template(
        template_path=TEMPLATE_DIR / "README.md",
        output_path=pasta_saida / "README.md",
        substituicoes=substituicoes,
    )

    # .gitignore
    shutil.copy2(
        TEMPLATE_DIR / ".gitignore",
        pasta_saida / ".gitignore",
    )
    info(".gitignore copiado")

    # ─── Passo 4: Copia o modelo.pkl ─────────────────────────────────────────
    print("\nCopiando modelo...")
    modelo_origem = Path(_get_nested(config, "model", "path"))
    modelo_destino = pasta_saida / "modelo.pkl"
    shutil.copy2(modelo_origem, modelo_destino)
    tamanho_mb = modelo_destino.stat().st_size / (1024 * 1024)
    info(f"modelo.pkl copiado ({tamanho_mb:.1f} MB)")

    if tamanho_mb > 10:
        aviso(
            f"modelo.pkl tem {tamanho_mb:.1f} MB. "
            "Para arquivos grandes no Hugging Face, use Git LFS. "
            "Veja as instruções de deploy abaixo."
        )

    # ─── Passo 5: Copia os snippets ───────────────────────────────────────────
    print("\nCopiando snippets...")
    copiar_snippets(pasta_saida / "snippets")

    # ─── Passo 6: Gera CSV de amostra ────────────────────────────────────────
    print("\nGerando dados de amostra...")
    gerar_sample_csv(
        data_path=_get_nested(config, "data", "path"),
        target_column=_get_nested(config, "data", "target_column"),
        output_path=pasta_saida / "data" / "sample_data.csv",
        n_linhas=50,
    )

    # ─── Passo 7: Cria pasta temp_outputs (necessária para os snippets) ───────
    (pasta_saida / "temp_outputs").mkdir(exist_ok=True)
    (pasta_saida / "temp_outputs" / ".gitkeep").write_text("", encoding="utf-8")

    # ─── Resumo e Instruções ─────────────────────────────────────────────────
    hf_space = _get_nested(config, "deploy", "hf_space_explicabilidade", default="")
    imprimir_instrucoes_deploy(
        nome_pasta=pasta_saida.name,
        tipo="explicabilidade",
        hf_space=hf_space,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Gera demo de explicabilidade a partir de um config.yaml.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python scripts/gerar_demo_explicabilidade.py examples/config_iris.yaml
  python scripts/gerar_demo_explicabilidade.py meu_projeto/config.yaml
        """
    )
    parser.add_argument(
        "config",
        type=str,
        help="Caminho para o arquivo config.yaml do projeto."
    )
    args = parser.parse_args()
    gerar_demo(args.config)


if __name__ == "__main__":
    main()

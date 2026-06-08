"""
gerar_demo_pipeline.py
──────────────────────
Script que lê um config.yaml e gera uma pasta de demo de pipeline completo
pronta para rodar localmente e fazer deploy no Hugging Face Spaces.

USO:
    python scripts/gerar_demo_pipeline.py examples/config_iris.yaml
    python scripts/gerar_demo_pipeline.py meu_projeto/config.yaml

O QUE ESTE SCRIPT FAZ:
    1. Lê e valida o config.yaml
    2. Cria a pasta de saída: demo-pipeline-[nome-do-projeto]/
    3. Gera o app.py a partir do template
    4. Gera os módulos src/ (preprocessing.py, training.py, evaluation.py)
    5. Copia os snippets SHAP e LIME
    6. Copia os dados COMPLETOS (não apenas amostra — pipeline precisa de tudo)
    7. Imprime instruções de deploy

ESTRUTURA GERADA:
    demo-pipeline-[nome]/
    ├── app.py
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    ├── data/
    │   └── dados_brutos.csv   ← Dataset completo
    ├── src/
    │   ├── __init__.py
    │   ├── preprocessing.py
    │   ├── training.py
    │   └── evaluation.py
    ├── snippets/
    │   ├── __init__.py
    │   ├── shap_explainer.py
    │   └── lime_explainer.py
    └── temp_outputs/          ← Pasta para outputs dos snippets
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS_DIR))

from utils import (
    carregar_config,
    construir_substituicoes,
    copiar_snippets,
    criar_arquivo_do_template,
    imprimir_instrucoes_deploy,
    info,
    aviso,
    erro,
    validar_config_demo_pipeline,
    _get_nested,
)

FRAMEWORK_ROOT = SCRIPTS_DIR.parent
TEMPLATE_EXPL  = FRAMEWORK_ROOT / "templates" / "demo-explicabilidade"
TEMPLATE_PIPE  = FRAMEWORK_ROOT / "templates" / "demo-pipeline"


def gerar_demo(caminho_config: str) -> None:
    """Orquestra a geração completa da demo de pipeline."""

    # ─── Passo 1: Config ─────────────────────────────────────────────────────
    print("\nLendo configuração...")
    config = carregar_config(caminho_config)
    validar_config_demo_pipeline(config)

    nome = _get_nested(config, "project", "name", default="projeto")
    print(f"  Projeto: {_get_nested(config, 'project', 'title', default='')}")

    # ─── Passo 2: Pasta de saída ──────────────────────────────────────────────
    pasta_saida = Path.cwd() / f"demo-pipeline-{nome}"

    if pasta_saida.exists():
        aviso(f"Pasta já existe: {pasta_saida}")
        resposta = input("  Sobrescrever? [s/N]: ").strip().lower()
        if resposta != "s":
            print("  Operação cancelada.")
            return
        shutil.rmtree(pasta_saida)

    pasta_saida.mkdir(parents=True)
    (pasta_saida / "data").mkdir()
    (pasta_saida / "src").mkdir()
    (pasta_saida / "temp_outputs").mkdir()
    (pasta_saida / "temp_outputs" / ".gitkeep").write_text("", encoding="utf-8")
    print(f"\nPasta de saída criada: {pasta_saida}")

    # ─── Passo 3: Arquivos de texto (com substituição de placeholders) ────────
    substituicoes = construir_substituicoes(config)
    print("\nGerando arquivos da demo...")

    criar_arquivo_do_template(
        template_path=TEMPLATE_PIPE / "app.py.template",
        output_path=pasta_saida / "app.py",
        substituicoes=substituicoes,
    )

    criar_arquivo_do_template(
        template_path=TEMPLATE_PIPE / "requirements.txt.template",
        output_path=pasta_saida / "requirements.txt",
        substituicoes=substituicoes,
    )

    criar_arquivo_do_template(
        template_path=TEMPLATE_PIPE / "README.md",
        output_path=pasta_saida / "README.md",
        substituicoes=substituicoes,
    )

    shutil.copy2(TEMPLATE_PIPE / ".gitignore", pasta_saida / ".gitignore")
    info(".gitignore copiado")

    # ─── Passo 4: Módulos src/ ────────────────────────────────────────────────
    print("\nGerando módulos src/...")

    # Copia preprocessing.py, training.py, evaluation.py do template
    # (eles são genéricos e funcionam sem substituição de placeholders)
    for modulo in ["__init__.py", "preprocessing.py", "training.py", "evaluation.py"]:
        origem = TEMPLATE_PIPE / "src" / modulo
        if origem.exists():
            shutil.copy2(origem, pasta_saida / "src" / modulo)
            info(f"src/{modulo}")
        else:
            aviso(f"Módulo não encontrado no template: {modulo}")

    # ─── Passo 5: Snippets ────────────────────────────────────────────────────
    print("\nCopiando snippets...")
    copiar_snippets(pasta_saida / "snippets")

    # ─── Passo 6: Dados completos ─────────────────────────────────────────────
    # (Pipeline precisa de todos os dados para treinar, não só amostra)
    print("\nCopiando dados...")
    data_path = Path(_get_nested(config, "data", "path"))
    destino_csv = pasta_saida / "data" / "dados_brutos.csv"
    shutil.copy2(data_path, destino_csv)
    n_linhas = sum(1 for _ in open(destino_csv, encoding="utf-8")) - 1
    info(f"dados_brutos.csv copiado ({n_linhas} amostras)")

    # ─── Passo 7: Instruções ─────────────────────────────────────────────────
    hf_space = _get_nested(config, "deploy", "hf_space_pipeline", default="")
    imprimir_instrucoes_deploy(
        nome_pasta=pasta_saida.name,
        tipo="pipeline",
        hf_space=hf_space,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Gera demo de pipeline completo a partir de um config.yaml.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python scripts/gerar_demo_pipeline.py examples/config_iris.yaml
  python scripts/gerar_demo_pipeline.py meu_projeto/config.yaml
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

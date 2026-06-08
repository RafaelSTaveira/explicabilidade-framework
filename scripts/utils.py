"""
utils.py — Funções auxiliares compartilhadas pelos scripts geradores.

Nenhum dos scripts de geração precisa reimplementar estas funções.
Tudo que é comum (ler config, copiar arquivos, printar instruções) fica aqui.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import yaml


# ─── Leitura de Configuração ─────────────────────────────────────────────────

def carregar_config(caminho_config: str | Path) -> dict:
    """
    Lê e valida um arquivo config.yaml.

    Caminhos de arquivo dentro do config (data.path, model.path) são
    resolvidos RELATIVAMENTE à pasta onde o config está localizado.

    Exemplo:
        config em: examples/config_iris.yaml
        data.path: "../../demo_assets/iris.csv"
        → resolvido para: demo_assets/iris.csv (relativo à raiz do workspace)

    Args:
        caminho_config: Caminho para o arquivo .yaml

    Returns:
        Dicionário com as configurações já com caminhos resolvidos.

    Raises:
        FileNotFoundError: Se o arquivo config não existir.
        yaml.YAMLError: Se o arquivo não for YAML válido.
        ValueError: Se campos obrigatórios estiverem faltando.
    """
    caminho_config = Path(caminho_config).resolve()

    if not caminho_config.exists():
        erro(f"Arquivo de configuração não encontrado: {caminho_config}")

    with open(caminho_config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config_dir = caminho_config.parent

    # Resolve caminhos relativos ao diretório do config
    for chave_caminho in [("data", "path"), ("model", "path")]:
        try:
            valor = config
            for chave in chave_caminho:
                valor = valor[chave]
            caminho_resolvido = (config_dir / valor).resolve()
            # Navega no dicionário para atribuir o valor resolvido
            d = config
            for chave in chave_caminho[:-1]:
                d = d[chave]
            d[chave_caminho[-1]] = str(caminho_resolvido)
        except (KeyError, TypeError):
            pass  # Campo não existe, será validado abaixo

    return config


def validar_config_demo_explicabilidade(config: dict) -> None:
    """
    Verifica se o config tem todos os campos necessários para a Demo de Explicabilidade.

    Raises:
        ValueError com mensagem clara sobre o campo que está faltando.
    """
    campos_obrigatorios = {
        "project.name": _get_nested(config, "project", "name"),
        "project.title": _get_nested(config, "project", "title"),
        "project.author": _get_nested(config, "project", "author"),
        "project.institution": _get_nested(config, "project", "institution"),
        "data.path": _get_nested(config, "data", "path"),
        "data.target_column": _get_nested(config, "data", "target_column"),
        "data.feature_columns": _get_nested(config, "data", "feature_columns"),
        "data.class_names": _get_nested(config, "data", "class_names"),
        "model.path": _get_nested(config, "model", "path"),
    }

    faltando = [campo for campo, valor in campos_obrigatorios.items() if valor is None]
    if faltando:
        erro(
            f"Os seguintes campos são obrigatórios e estão faltando no config:\n"
            + "\n".join(f"  - {c}" for c in faltando)
            + "\n\nConsulte examples/config_iris.yaml para ver um exemplo completo."
        )

    # Verifica se os arquivos existem
    data_path = Path(_get_nested(config, "data", "path"))
    model_path = Path(_get_nested(config, "model", "path"))

    if not data_path.exists():
        erro(
            f"Arquivo de dados não encontrado: {data_path}\n"
            f"Verifique o campo 'data.path' no seu config.yaml."
        )

    if not model_path.exists():
        erro(
            f"Arquivo do modelo não encontrado: {model_path}\n"
            f"Verifique o campo 'model.path' no seu config.yaml."
        )


def validar_config_demo_pipeline(config: dict) -> None:
    """Verifica os campos necessários para a Demo de Pipeline."""
    validar_config_demo_explicabilidade(config)  # inclui os mesmos campos base

    campos_extras = {
        "preprocessing.normalization": _get_nested(config, "preprocessing", "normalization"),
        "split.test_size": _get_nested(config, "split", "test_size"),
        "split.random_state": _get_nested(config, "split", "random_state"),
        "model.type": _get_nested(config, "model", "type"),
    }

    faltando = [campo for campo, valor in campos_extras.items() if valor is None]
    if faltando:
        erro(
            f"Os seguintes campos são necessários para a Demo de Pipeline:\n"
            + "\n".join(f"  - {c}" for c in faltando)
        )


# ─── Substituição de Placeholders ────────────────────────────────────────────

def substituir_placeholders(conteudo: str, substituicoes: dict) -> str:
    """
    Substitui todos os {{PLACEHOLDERS}} em uma string.

    Args:
        conteudo: Texto do template (ex: conteúdo de app.py.template)
        substituicoes: Dicionário {placeholder: valor}

    Returns:
        Texto com todos os placeholders substituídos.
    """
    for placeholder, valor in substituicoes.items():
        conteudo = conteudo.replace(placeholder, str(valor))
    return conteudo


def _sanitizar_string(valor: str) -> str:
    """
    Prepara um valor de texto para ser inserido dentro de uma string Python.

    Problemas que esta função resolve:
    - YAML com bloco '>' adiciona '\n' no final → strip() remove
    - Quebras de linha no meio do texto → collapsed em espaço
    - Aspas duplas no texto → escapadas para não quebrar a string Python
    """
    return (
        str(valor)
        .strip()
        .replace("\n", " ")
        .replace('"', '\\"')
    )


def construir_substituicoes(config: dict) -> dict:
    """
    Constrói o dicionário de substituições a partir do config.

    Todos os valores de texto que aparecem como {{PLACEHOLDER}} nos templates
    são definidos aqui.
    """
    return {
        "{{PROJECT_TITLE}}": _sanitizar_string(_get_nested(config, "project", "title", default="")),
        "{{PROJECT_DESCRIPTION}}": _sanitizar_string(_get_nested(config, "project", "description", default="")),
        "{{AUTHOR}}": _sanitizar_string(_get_nested(config, "project", "author", default="")),
        "{{INSTITUTION}}": _sanitizar_string(_get_nested(config, "project", "institution", default="")),
        "{{GITLAB_REPO}}": _get_nested(config, "project", "gitlab_repo", default="#"),
        "{{HF_SPACE_EXPLICABILIDADE}}": _get_nested(
            config, "deploy", "hf_space_explicabilidade", default=""
        ),
        "{{HF_SPACE_PIPELINE}}": _get_nested(
            config, "deploy", "hf_space_pipeline", default=""
        ),
        # Listas Python como strings literais (ex: '["a", "b", "c"]')
        "{{FEATURE_NAMES}}": repr(_get_nested(config, "data", "feature_columns", default=[])),
        "{{CLASS_NAMES}}": repr(_get_nested(config, "data", "class_names", default=[])),
        "{{TARGET_COLUMN}}": _get_nested(config, "data", "target_column", default="target"),
        # Parâmetros do pipeline
        "{{NORMALIZATION}}": _get_nested(config, "preprocessing", "normalization", default="StandardScaler"),
        "{{TEST_SIZE}}": str(_get_nested(config, "split", "test_size", default=0.2)),
        "{{RANDOM_STATE}}": str(_get_nested(config, "split", "random_state", default=42)),
        "{{MODEL_TYPE}}": _get_nested(config, "model", "type", default="RandomForest"),
        "{{N_ESTIMATORS}}": str(
            _get_nested(config, "model", "hyperparameters", "n_estimators", default=100)
        ),
        "{{MAX_DEPTH}}": str(
            _get_nested(config, "model", "hyperparameters", "max_depth", default=None)
        ),
    }


# ─── Operações de Arquivo ────────────────────────────────────────────────────

def copiar_snippets(pasta_destino: Path) -> None:
    """
    Copia os snippets SHAP e LIME para dentro da pasta da demo gerada.

    A demo precisa dos snippets localmente para rodar no Hugging Face Spaces.
    """
    pasta_destino.mkdir(parents=True, exist_ok=True)

    # Origem: snippets/ na raiz do framework
    framework_root = Path(__file__).parent.parent
    pasta_origem = framework_root / "snippets"

    arquivos = ["shap_explainer.py", "lime_explainer.py"]
    for arquivo in arquivos:
        origem = pasta_origem / arquivo
        if origem.exists():
            shutil.copy2(origem, pasta_destino / arquivo)
            info(f"  Snippet copiado: {arquivo}")
        else:
            aviso(f"  Snippet não encontrado: {origem} — crie o arquivo manualmente.")

    # Cria __init__.py para que Python encontre os snippets como módulo
    init = pasta_destino / "__init__.py"
    init.write_text('"""Snippets de explicabilidade — HAILab."""\n', encoding="utf-8")


def gerar_sample_csv(
    data_path: str | Path,
    target_column: str,
    output_path: str | Path,
    n_linhas: int = 50,
) -> None:
    """
    Cria um CSV de amostra com as primeiras n_linhas do dataset original.

    A demo usa esse CSV como dados de exemplo para não precisar do dataset completo.
    """
    import pandas as pd

    df = pd.read_csv(data_path)
    df.head(n_linhas).to_csv(output_path, index=False)
    info(f"  CSV de amostra criado: {output_path} ({n_linhas} linhas)")


def criar_arquivo_do_template(
    template_path: Path,
    output_path: Path,
    substituicoes: dict,
) -> None:
    """
    Lê um template .template, aplica substituições e salva no output_path.
    """
    conteudo = template_path.read_text(encoding="utf-8")
    conteudo = substituir_placeholders(conteudo, substituicoes)
    output_path.write_text(conteudo, encoding="utf-8")
    info(f"  Arquivo gerado: {output_path.name}")


# ─── Instruções de Deploy ────────────────────────────────────────────────────

def imprimir_instrucoes_deploy(nome_pasta: str, tipo: str, hf_space: str = "") -> None:
    """Imprime as instruções de deploy no Hugging Face Spaces."""
    separador = "=" * 60

    print()
    print(separador)
    print(f"  DEMO GERADA COM SUCESSO!")
    print(separador)
    print()
    print(f"  Pasta: {nome_pasta}/")
    print()
    print("  PRÓXIMOS PASSOS:")
    print()
    print("  1. Teste localmente:")
    print(f"     cd {nome_pasta}")
    print("     pip install -r requirements.txt")
    print("     streamlit run app.py")
    print()
    print("  2. Faça deploy no Hugging Face Spaces:")
    print("     a) Acesse https://huggingface.co/new-space")
    print("     b) Preencha o nome do Space (ex: " + (hf_space or "hailab/meu-projeto-demo") + ")")
    print("     c) Selecione SDK: Streamlit")
    print("     d) Clone o Space criado:")
    print(f"        git clone https://huggingface.co/spaces/{hf_space or 'hailab/NOME-DO-SPACE'}")
    print()
    print("     e) Copie os arquivos gerados para dentro do clone:")
    print(f"        cp -r {nome_pasta}/* NOME-DO-CLONE/")
    print()
    print("     f) Configure Git LFS (para modelo.pkl):")
    print("        git lfs install")
    print('        git lfs track "*.pkl"')
    print("        git add .gitattributes")
    print()
    print("     g) Faça push:")
    print("        git add .")
    print('        git commit -m "feat: adiciona demo de explicabilidade"')
    print("        git push")
    print()
    print("     h) Acesse o Space em 1-2 minutos:")
    print(f"        https://huggingface.co/spaces/{hf_space or 'hailab/NOME-DO-SPACE'}")
    print()
    print(separador)


# ─── Auxiliares Internas ─────────────────────────────────────────────────────

def _get_nested(d: dict, *chaves: str, default: Any = None) -> Any:
    """Acessa valores aninhados em um dicionário com segurança."""
    atual = d
    for chave in chaves:
        if not isinstance(atual, dict) or chave not in atual:
            return default
        atual = atual[chave]
    return atual if atual is not None else default


def info(mensagem: str) -> None:
    """Imprime mensagem informativa com prefixo [OK]."""
    print(f"  [OK] {mensagem}")


def aviso(mensagem: str) -> None:
    """Imprime aviso com prefixo [AVISO]."""
    print(f"  [AVISO] {mensagem}", file=sys.stderr)


def erro(mensagem: str) -> None:
    """Imprime erro e encerra o script."""
    print(f"\n  [ERRO] {mensagem}\n", file=sys.stderr)
    sys.exit(1)

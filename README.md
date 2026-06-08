# ML Explainability Framework

Framework para gerar automaticamente demos públicas de projetos de ML com explicabilidade SHAP + LIME, pronto para deploy no Hugging Face Spaces.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)

> Desenvolvido por **Rafael Taveira** — [HAILab](https://hailab.inf.ufg.br/) · Universidade Federal de Goiás

---

## O que é este framework?

Quando você termina um projeto de ML e precisa publicar:
- Um **link** para revisores/banca verem a explicabilidade funcionando ao vivo
- Um **link** mostrando todas as etapas do experimento com transparência

Este framework pega o seu projeto existente (modelo treinado + dados) e **gera automaticamente** as duas demos em segundos, prontas para colocar no Hugging Face Spaces.

---

## Dois tipos de demo

| Demo | Para quem | O que mostra |
|------|-----------|--------------|
| **Explicabilidade** | Revisores, público geral | SHAP + LIME interativos — o usuário escolhe uma amostra e vê a explicação |
| **Pipeline** | Banca, pesquisadores | Cada etapa do experimento: dados → pré-processamento → treino → avaliação → SHAP |

---

## Instalação

```bash
# Instala apenas as dependências dos scripts geradores (não das demos)
pip install pyyaml pandas
```

---

## Quick Start (exemplo com Iris)

```bash
# 1. Entre na pasta do framework
cd explicabilidade-framework

# 2. Gere a Demo de Explicabilidade
python scripts/gerar_demo_explicabilidade.py examples/config_iris.yaml

# 3. Teste localmente
cd demo-explicabilidade-iris
pip install -r requirements.txt
streamlit run app.py

# 4. Gere a Demo de Pipeline
cd ..
python scripts/gerar_demo_pipeline.py examples/config_iris.yaml

# 5. Teste localmente
cd demo-pipeline-iris
pip install -r requirements.txt
streamlit run app.py
```

---

## Como usar para o seu projeto

1. **Copie** `examples/config_iris.yaml` para uma nova pasta do seu projeto
2. **Edite** o arquivo copiado com os dados do seu projeto
3. **Execute** os scripts de geração

Veja o [TUTORIAL.md](TUTORIAL.md) para um guia passo a passo completo.

---

## Estrutura do Framework

```
explicabilidade-framework/
├── README.md              ← Este arquivo
├── TUTORIAL.md            ← Tutorial passo a passo
├── requirements.txt       ← Dependências dos scripts
│
├── templates/             ← Templates das demos (não edite diretamente)
│   ├── demo-explicabilidade/
│   └── demo-pipeline/
│
├── scripts/               ← Scripts de geração
│   ├── gerar_demo_explicabilidade.py
│   ├── gerar_demo_pipeline.py
│   └── utils.py
│
├── examples/              ← Exemplos de config.yaml
│   ├── config_iris.yaml        ← Funcional (aponta para demo_assets/)
│   └── config_absenteismo.yaml ← Referência (adaptar)
│
└── snippets/              ← Cópia dos snippets do GitLab
    ├── shap_explainer.py
    └── lime_explainer.py
```

---

## Contribuindo

Contribuições são bem-vindas! Você pode:
- Adicionar novos templates em `templates/`
- Adicionar exemplos de config em `examples/`
- Melhorar os scripts em `scripts/`

Abra uma [issue](../../issues) ou [pull request](../../pulls) no GitHub.

---

**Autor:** Rafael Taveira — [GitHub](https://github.com/RafaelSTaveira)  
**Instituição:** HAILab — Human and Artificial Intelligence Lab | Universidade Federal de Goiás

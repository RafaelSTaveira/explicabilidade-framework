# Tutorial Completo do HAILab Explicabilidade Framework

Este tutorial guia você do zero até ter dois links públicos no Hugging Face Spaces.  
**Tempo estimado:** 20–30 minutos na primeira vez. 5 minutos nas próximas.

---

## Índice

1. [Pré-requisitos](#1-pré-requisitos)
2. [O que você precisa ter pronto](#2-o-que-você-precisa-ter-pronto)
3. [Instalar o framework](#3-instalar-o-framework)
4. [Criar seu arquivo config.yaml](#4-criar-seu-arquivo-configyaml)
5. [Gerar a Demo de Explicabilidade](#5-gerar-a-demo-de-explicabilidade)
6. [Testar localmente](#6-testar-localmente)
7. [Deploy no Hugging Face Spaces](#7-deploy-no-hugging-face-spaces)
8. [Gerar a Demo de Pipeline](#8-gerar-a-demo-de-pipeline)
9. [Colocar os links no seu artigo](#9-colocar-os-links-no-seu-artigo)
10. [Adaptar para outro projeto](#10-adaptar-para-outro-projeto)
11. [Problemas comuns](#11-problemas-comuns)

---

## 1. Pré-requisitos

Você precisa ter instalado:

- **Python 3.10 ou superior**
  Verifique: `python --version`

- **Git**
  Verifique: `git --version`

- **Uma conta no Hugging Face** (gratuita)
  Crie em: https://huggingface.co/join

Não precisa ter Docker nem conhecimento avançado.

---

## 2. O que você precisa ter pronto

Antes de usar o framework, você já deve ter:

| O que | Onde fica | Exemplo |
|-------|-----------|---------|
| **Modelo treinado** | Um arquivo `.pkl` | `modelo.pkl` |
| **Dataset** | Um arquivo `.csv` | `iris.csv` |

O CSV deve ter:
- Uma coluna por feature (as mesmas usadas no treino)
- Uma coluna alvo (com valores numéricos: 0, 1, 2... ou texto)

O modelo `.pkl` deve ser treinado com scikit-learn (ou compatível: XGBoost, etc.).

---

## 3. Instalar o framework

```bash
# 1. Navegue até a pasta do framework
cd explicabilidade-framework

# 2. Instale as dependências mínimas dos scripts
pip install pyyaml pandas
```

É isso. Não precisa instalar shap, lime, streamlit aqui — essas dependências
ficam nas demos geradas (cada demo tem seu próprio `requirements.txt`).

---

## 4. Criar seu arquivo config.yaml

O `config.yaml` é o único arquivo que você precisa editar. Ele descreve seu projeto.

**Passo 1:** Copie o exemplo do Iris como ponto de partida:

```bash
cp examples/config_iris.yaml meu_config.yaml
```

**Passo 2:** Abra `meu_config.yaml` e edite cada campo:

```yaml
# ─── Informações do Projeto ───────────────────────────────────────────────────
project:
  name: "meu-projeto"          # MUDE: nome curto, sem espaços (será o nome da pasta gerada)
  title: "Título da Demo"      # MUDE: título completo exibido na interface
  description: >
    Descreva brevemente o seu projeto aqui.
  author: "Seu Nome"           # MUDE: seu nome
  institution: "HAILab - UFG" # geralmente deixa assim
  gitlab_repo: "https://gitlab.com/hailab/SEU-REPOSITORIO"  # MUDE: link do seu repo

# ─── Dados ───────────────────────────────────────────────────────────────────
data:
  path: "/caminho/completo/para/seus/dados.csv"  # MUDE: caminho absoluto ou relativo
  target_column: "nome_coluna_alvo"              # MUDE: ex: "target", "species", "label"
  feature_columns:                               # MUDE: lista de features do modelo
    - "feature_1"
    - "feature_2"
    - "feature_3"
  class_names:                                   # MUDE: nome de cada classe (índice 0, 1, 2...)
    - "Classe A"
    - "Classe B"

# ─── Modelo ───────────────────────────────────────────────────────────────────
model:
  path: "/caminho/completo/para/modelo.pkl"      # MUDE: caminho para o .pkl
  type: "RandomForest"                           # RandomForest | XGBoost | LogisticRegression
  hyperparameters:
    n_estimators: 100
    max_depth: null
    random_state: 42

# ─── Pipeline (apenas para Demo 2) ───────────────────────────────────────────
preprocessing:
  normalization: "StandardScaler"               # StandardScaler | MinMaxScaler | none

split:
  test_size: 0.2
  random_state: 42

# ─── Hugging Face (opcional, mas recomendado) ─────────────────────────────────
deploy:
  hf_space_explicabilidade: "hailab/meu-projeto-explicabilidade"
  hf_space_pipeline: "hailab/meu-projeto-pipeline"
```

### Dica: caminhos absolutos vs relativos

O `path` dos dados e do modelo pode ser:
- **Absoluto:** `"C:/Users/Joao/projetos/meu-projeto/dados.csv"` (Windows)
- **Relativo** ao arquivo config: `"../../dados.csv"` (se config está em `examples/`)

Recomendamos usar **caminhos absolutos** para evitar confusão.

---

## 5. Gerar a Demo de Explicabilidade

Com o config pronto, rode:

```bash
# Esteja dentro da pasta explicabilidade-framework/
python scripts/gerar_demo_explicabilidade.py meu_config.yaml
```

Você verá algo como:

```
Lendo configuração...
  Projeto: Meu Projeto de ML
  Nome interno: meu-projeto

Pasta de saída criada: demo-explicabilidade-meu-projeto/

Gerando arquivos da demo...
  [OK] app.py
  [OK] requirements.txt
  [OK] README.md
  [OK] .gitignore copiado

Copiando modelo...
  [OK] modelo.pkl copiado (2.3 MB)

Copiando snippets...
  [OK] shap_explainer.py
  [OK] lime_explainer.py

Gerando dados de amostra...
  [OK] CSV de amostra criado: sample_data.csv (50 linhas)

============================================================
  DEMO GERADA COM SUCESSO!
============================================================
...instruções de deploy...
```

A pasta `demo-explicabilidade-meu-projeto/` foi criada no diretório atual.

---

## 6. Testar localmente

Antes de fazer deploy, teste que tudo funciona:

```bash
# Entre na pasta gerada
cd demo-explicabilidade-meu-projeto

# Instale as dependências da demo (não confundir com as do framework)
pip install -r requirements.txt

# Rode o app
streamlit run app.py
```

O navegador abrirá em `http://localhost:8501`.

**O que testar:**
- A predição aparece para a amostra 0?
- O botão "Calcular SHAP" funciona?
- O botão "Calcular LIME" funciona?
- O upload de CSV funciona?

Se algo der errado, veja a seção [Problemas Comuns](#11-problemas-comuns).

---

## 7. Deploy no Hugging Face Spaces

### 7.1. Criar o Space no Hugging Face

1. Acesse: **https://huggingface.co/new-space**
2. Preencha os campos:
   - **Owner:** selecione `hailab` (ou sua conta pessoal)
   - **Space name:** o nome do Space (ex: `iris-explicabilidade`)
   - **License:** MIT
   - **SDK:** selecione **Streamlit**
   - **Visibility:** Public
3. Clique em **"Create Space"**

### 7.2. Clonar o Space localmente

```bash
# Substitua USUARIO/NOME-DO-SPACE pelo que você criou
git clone https://huggingface.co/spaces/USUARIO/NOME-DO-SPACE
cd NOME-DO-SPACE
```

### 7.3. Copiar os arquivos da demo para o clone

```bash
# Substitua o caminho abaixo pelo caminho real da pasta gerada
cp -r /caminho/para/demo-explicabilidade-meu-projeto/* .
```

No Windows (PowerShell):
```powershell
Copy-Item "C:\caminho\para\demo-explicabilidade-meu-projeto\*" -Destination "." -Recurse
```

### 7.4. Configurar Git LFS (para o modelo.pkl)

O `modelo.pkl` é um arquivo binário. O Hugging Face usa Git LFS para isso:

```bash
# Instala o Git LFS (apenas uma vez por máquina)
git lfs install

# Declara que arquivos .pkl devem usar LFS
git lfs track "*.pkl"

# Adiciona o arquivo .gitattributes que foi criado
git add .gitattributes
```

### 7.5. Fazer push

```bash
git add .
git commit -m "feat: adiciona demo de explicabilidade"
git push
```

O Hugging Face vai pedir seu **nome de usuário** e um **token de acesso**.

**Para criar o token:**
1. Acesse https://huggingface.co/settings/tokens
2. Clique em "New token"
3. Selecione "Write"
4. Copie e cole quando o git pedir a senha

### 7.6. Acompanhar o deploy

Após o push, acesse o Space:
```
https://huggingface.co/spaces/USUARIO/NOME-DO-SPACE
```

A demo leva **1–3 minutos** para iniciar. Você verá "Building..." e depois "Running".

---

## 8. Gerar a Demo de Pipeline

Mesmo processo, script diferente:

```bash
# Dentro de explicabilidade-framework/
python scripts/gerar_demo_pipeline.py meu_config.yaml

# Teste localmente
cd demo-pipeline-meu-projeto
pip install -r requirements.txt
streamlit run app.py
```

Para o deploy, repita os Passos 7.1 a 7.6 com um Space diferente
(ex: `iris-pipeline` em vez de `iris-explicabilidade`).

---

## 9. Colocar os links no seu artigo

Após o deploy, você terá dois links no formato:
```
https://huggingface.co/spaces/hailab/iris-explicabilidade
https://huggingface.co/spaces/hailab/iris-pipeline
```

No seu artigo (ABNT), cite como:

```
HAILAB. Demo Interativa de Explicabilidade — Iris. Disponível em:
<https://huggingface.co/spaces/hailab/iris-explicabilidade>. Acesso em: [data].
```

---

## 10. Adaptar para outro projeto

Para usar com um projeto diferente do Iris:

1. **Copie** `examples/config_iris.yaml` → `config_meu_projeto.yaml`
2. **Troque:**
   - `project.name`, `title`, `description`, `author`
   - `data.path` → caminho para seu CSV
   - `data.target_column` → nome da coluna alvo
   - `data.feature_columns` → lista das features do seu modelo
   - `data.class_names` → nomes das classes (índice 0, 1, 2...)
   - `model.path` → caminho para seu `.pkl`
3. **Execute** os scripts de geração

O resto é automático.

---

## 11. Problemas Comuns

### "Arquivo de dados não encontrado"
Verifique o campo `data.path` no seu config.yaml.
Se você usou caminho relativo, lembre que é relativo ao **arquivo config**, não ao diretório atual.
Use caminho absoluto para evitar confusão.

### "Módulo shap não encontrado" na demo local
```bash
pip install shap==0.44.1
```
No Windows, pode precisar das Build Tools C++: https://visualstudio.microsoft.com/visual-cpp-build-tools/

### "ModuleNotFoundError: No module named 'snippets'"
O `app.py` precisa ser executado de dentro da pasta da demo:
```bash
cd demo-explicabilidade-meu-projeto  # entre na pasta primeiro
streamlit run app.py                 # depois rode
```

### O Space no HF mostra "Error" logo após o push
Verifique os logs clicando em "Build logs" na página do Space.
O problema mais comum é o `modelo.pkl` não ter sido enviado via Git LFS.
Certifique-se de que rodou `git lfs install` e `git lfs track "*.pkl"` antes do commit.

### LIME demora muito
Isso é normal para datasets grandes. O LIME gera centenas de amostras perturbadas.
Por padrão usa 5000 amostras — pode ser rápido no Iris mas lento em outros datasets.

### Não quero criar conta no Hugging Face
Alternativa gratuita: **Streamlit Community Cloud**
1. Acesse https://share.streamlit.io/
2. Faça login com GitHub
3. Conecte o repositório GitHub com os arquivos da demo

---

**Dúvidas?** Abra uma issue no repositório do framework ou pergunte no grupo do HAILab.

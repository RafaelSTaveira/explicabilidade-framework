"""
Snippet: Explicabilidade LOCAL com LIME
---------------------------------------
Gera explicacao LOCAL para uma predicao individual usando LIME.

PERGUNTA QUE ESTE SNIPPET RESPONDE:
  "Por que o modelo classificou ESTA amostra especifica desta forma?
   Quais features contribuiram positivamente ou negativamente para
   esta predicao em particular?"

IMPORTANTE — ESCOPO LOCAL:
  - Este snippet explica UMA unica amostra por vez.
  - A explicacao NAO vale para o modelo como um todo.
  - Para ver importancia global de features, use o snippet SHAP.

AVISO SOBRE ESCALA DOS DADOS:
  Se os dados passados ao LIME ja foram pre-processados (por exemplo,
  normalizados com StandardScaler, MinMaxScaler, etc.), os intervalos
  exibidos na explicacao estarao na escala TRANSFORMADA, nao na unidade
  original do problema.

  Exemplo: se "idade" foi normalizada com StandardScaler,
  o intervalo "0.50 < idade <= 1.20" significa que o valor NORMALIZADO
  de idade esta nesse intervalo — nao que a idade em anos esta entre 0.50 e 1.20.

  Para converter de volta para a escala original, use o metodo inverse_transform
  do seu scaler. Mas para fins de explicabilidade, o que importa e a direcao
  do impacto (positivo ou negativo), nao o valor exato do intervalo.

COMPATIBILIDADE:
  Funciona com qualquer classificador tabular sklearn-compativel que
  exponha o metodo predict_proba.

INSTALACAO:
  pip install lime

EXEMPLO DE USO:
  from lime_explainer import explicar_localmente_com_lime

  explicar_localmente_com_lime(
      modelo=meu_modelo_treinado,
      X_train=X_train,
      X_test=X_test,
      feature_names=["idade", "renda", "score"],
      class_names=["negado", "aprovado"],
      indice_exemplo=0,
      pasta_saida="outputs"
  )
  # Saida: outputs/lime_local_explicacao.html
"""

from lime.lime_tabular import LimeTabularExplainer
from pathlib import Path
from typing import Optional


def explicar_localmente_com_lime(
    modelo,
    X_train,
    X_test,
    feature_names: list,
    class_names: Optional[list] = None,
    indice_exemplo: int = 0,
    pasta_saida: str = "outputs",
):
    """
    Gera explicacao LOCAL para uma amostra especifica usando LIME.

    O LIME cria um modelo linear simples em torno da amostra escolhida,
    perturbando os valores de entrada e observando como a predicao muda.
    O resultado mostra quais features mais influenciaram AQUELA predicao especifica.

    ATENCAO: Se X_train e X_test estiverem em escala transformada
    (ex: StandardScaler), os intervalos exibidos estarao nessa escala,
    nao na unidade original do dado.

    Parametros:
        modelo        : classificador treinado com metodo predict_proba.
        X_train       : dados de treino (o LIME usa para estimar as distribuicoes).
        X_test        : dados de teste de onde sai a amostra a ser explicada.
        feature_names : lista com os nomes das features.
        class_names   : nomes das classes (opcional).
        indice_exemplo: indice da amostra em X_test a ser explicada (padrao: 0).
        pasta_saida   : pasta onde o HTML sera salvo (criada automaticamente).

    Retorna:
        exp: objeto de explicacao LIME (permite acesso programatico aos pesos).
    """
    Path(pasta_saida).mkdir(parents=True, exist_ok=True)

    print(f"  [LIME] Criando explainer com base nos dados de treino...")
    print(f"         (o LIME usa o treino para aprender a distribuicao das features)")

    explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )

    print(f"  [LIME] Gerando explicacao local para a amostra {indice_exemplo}...")

    exp = explainer.explain_instance(
        data_row=X_test[indice_exemplo],
        predict_fn=modelo.predict_proba,
        num_features=len(feature_names),
    )

    # Identificar a classe mais provavel para esta amostra
    classe_explicada = exp.available_labels()[0]
    nome_classe = class_names[classe_explicada] if class_names else str(classe_explicada)

    print(f"\n  [LIME] Explicacao para a amostra {indice_exemplo}")
    print(f"         Classe explicada: {nome_classe} (indice {classe_explicada})")
    print()
    print("         Como ler: peso positivo = feature EMPURROU para esta classe")
    print("                   peso negativo = feature AFASTOU desta classe")
    print()
    print("         AVISO: Se os dados foram pre-processados (ex: StandardScaler),")
    print("         os intervalos abaixo estao na escala TRANSFORMADA,")
    print("         nao necessariamente na unidade original do problema.")
    print()
    print(f"         {'PESO':>10}  |  CONDICAO DA FEATURE")
    print(f"         {'-'*10}--|--{'-'*35}")
    for feature, peso in exp.as_list(label=classe_explicada):
        indicador = ">>>" if abs(peso) == max(abs(p) for _, p in exp.as_list(label=classe_explicada)) else "   "
        print(f"         {peso:>+10.4f}  |  {indicador} {feature}")

    caminho_html = str(Path(pasta_saida) / "lime_local_explicacao.html")
    exp.save_to_file(caminho_html)

    print()
    print(f"  [LIME] Explicacao interativa salva em: {caminho_html}")
    print("         Abra este arquivo no navegador para visualizar o grafico interativo.")

    return exp

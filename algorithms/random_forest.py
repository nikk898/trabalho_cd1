"""
Avaliação final do Random Forest.

Compara duas configurações de hiperparâmetros:
  - Padrão: 300 árvores e os demais parâmetros no padrão do scikit-learn.
  - Melhor da grade: a combinação escolhida pelo GridSearchCV
    (melhores_hiperparametros.json, gerado por hiperparametros.py).

Cada configuração é treinada UMA vez com todo o conjunto de treino e avaliada
UMA vez no conjunto de teste, que o modelo nunca viu. A configuração final
(a que será salva e usada na etapa de importância dos atributos) é escolhida
pelo F1 macro da VALIDAÇÃO CRUZADA, nunca pelo desempenho no teste, para o
teste não influenciar nenhuma decisão.

O modelo escolhido é salvo em modelo_final.joblib.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import cross_val_score

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "pre-processing" / "geral"))  # noqa: E402
sys.path.append(str(RAIZ / "pre-processing" / "random_forest"))  # noqa: E402

from divisao_treino_teste import CV, SCORING, carregar_treino_teste  # noqa: E402
from tipagens import ORDEM_CLASSE  # noqa: E402

from hiperparametros import (ARQUIVO_RESULTADO,  # noqa: E402
                             criar_pipeline)

ARQUIVO_MODELO = Path(__file__).resolve().parent / "modelo_final.joblib"

CONFIG_PADRAO = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
}


def carregar_hiperparametros():
    if not ARQUIVO_RESULTADO.exists():
        raise FileNotFoundError(
            f"{ARQUIVO_RESULTADO.name} não encontrado. "
            "Rode hiperparametros.py antes.")
    return json.loads(ARQUIVO_RESULTADO.read_text(encoding="utf-8"))


def metricas_por_classe(y_real, y_pred):
    """Precisão, recall e F1 de cada classe, em português."""
    relatorio = classification_report(y_real, y_pred, labels=ORDEM_CLASSE,
                                      output_dict=True, zero_division=0)
    tabela = pd.DataFrame(relatorio).T.loc[ORDEM_CLASSE]
    tabela = tabela.rename(columns={"precision": "Precisão",
                                    "recall": "Recall",
                                    "f1-score": "F1",
                                    "support": "Alunos"})
    tabela["Alunos"] = tabela["Alunos"].astype(int)
    return tabela


def matriz_confusao(y_real, y_pred):
    """Linhas: classe real. Colunas: classe prevista."""
    matriz = confusion_matrix(y_real, y_pred, labels=ORDEM_CLASSE)
    return pd.DataFrame(matriz,
                        index=[f"Real {c}" for c in ORDEM_CLASSE],
                        columns=[f"Prev. {c}" for c in ORDEM_CLASSE])


def avaliar_configuracao(nome, hiperparametros, X_train, X_test,
                         y_train, y_test):
    """Validação cruzada no treino + treino definitivo + avaliação no teste."""
    # Validação cruzada (só treino): base para escolher a configuração.
    notas = cross_val_score(criar_pipeline(**hiperparametros), X_train,
                            y_train, cv=CV, scoring=SCORING, n_jobs=-1)

    # Treino definitivo: todo o conjunto de treino, uma vez.
    modelo = criar_pipeline(**hiperparametros)
    modelo.set_params(modelo__n_jobs=-1)
    modelo.fit(X_train, y_train)

    # Avaliação: previsão no teste, comparada com o gabarito (y_test).
    y_pred = modelo.predict(X_test)

    print(f"\n{'=' * 60}\nConfiguração: {nome}\n{'=' * 60}")
    print("Hiperparâmetros usados:")
    for chave, valor in hiperparametros.items():
        print(f"  {chave}: {valor}")
    print(f"\nF1 macro na validação cruzada: {notas.mean():.4f} "
          f"(desvio {notas.std():.4f})")
    print(f"F1 macro no teste: {f1_score(y_test, y_pred, average='macro'):.4f}")
    print(f"Acurácia no teste: {accuracy_score(y_test, y_pred):.4f}")
    print("\nMétricas por classe:")
    print(metricas_por_classe(y_test, y_pred).to_string(float_format="%.4f"))
    print("\nMatriz de confusão (linhas = real, colunas = previsto):")
    print(matriz_confusao(y_test, y_pred).to_string())

    recalls = recall_score(y_test, y_pred, labels=ORDEM_CLASSE, average=None,
                           zero_division=0)
    resumo = {"Configuração": nome,
              "F1 macro (CV)": notas.mean(),
              "Desvio (CV)": notas.std(),
              "F1 macro (teste)": f1_score(y_test, y_pred, average="macro"),
              "Acurácia (teste)": accuracy_score(y_test, y_pred)}
    for classe, r in zip(ORDEM_CLASSE, recalls):
        resumo[f"Recall {classe}"] = r
    return modelo, resumo


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()
    salvo = carregar_hiperparametros()

    configuracoes = {
        "Padrão": CONFIG_PADRAO,
        "Melhor da grade": salvo["hiperparametros"],
    }

    modelos, resumos = {}, []
    for nome, hiperparametros in configuracoes.items():
        modelos[nome], resumo = avaliar_configuracao(
            nome, hiperparametros, X_train, X_test, y_train, y_test)
        resumos.append(resumo)

    comparacao = pd.DataFrame(resumos).set_index("Configuração")
    print(f"\n{'=' * 60}\nComparação das configurações\n{'=' * 60}")
    print(comparacao.to_string(float_format="%.4f"))

    # A escolha usa SÓ a validação cruzada, nunca o teste.
    escolhida = comparacao["F1 macro (CV)"].idxmax()
    print(f"\nConfiguração escolhida (maior F1 macro na validação cruzada): "
          f"{escolhida}")

    joblib.dump(modelos[escolhida], ARQUIVO_MODELO)
    print(f"Modelo salvo em {ARQUIVO_MODELO.name}")

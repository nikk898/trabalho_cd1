import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import cross_val_score

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "pre-processing" / "geral"))
sys.path.append(str(RAIZ / "pre-processing" / "logistic_regression"))

from divisao_treino_teste import carregar_treino_teste
from tipagens import ORDEM_CLASSE

from balanceamento import criar_pipeline
from hiperparametros import ARQUIVO_RESULTADO

from divisao_treino_teste import CV, SCORING

ARQUIVO_MODELO = Path(__file__).resolve().parent / "modelo_final.joblib"


def _versao():
    return tuple(int(x) for x in sklearn.__version__.split(".")[:2])


def _configuracoes():
    if _versao() >= (1, 8):
        padrao = {"C": 1, "solver": "lbfgs", "l1_ratio": 0}
        grade = {"C": 0.1, "solver": "saga", "l1_ratio": 0.5}
    else:
        padrao = {"C": 1, "solver": "lbfgs", "penalty": "l2"}
        grade = {"C": 0.1, "solver": "saga", "penalty": "elasticnet",
                 "l1_ratio": 0.5}
    return {"Padrão": padrao, "Melhor da grade": grade}


def carregar_hiperparametros():
    if not ARQUIVO_RESULTADO.exists():
        raise FileNotFoundError(
            f"{ARQUIVO_RESULTADO.name} não encontrado. "
            "Rode hiperparametros.py antes.")
    return json.loads(ARQUIVO_RESULTADO.read_text(encoding="utf-8"))


def metricas_por_classe(y_real, y_pred):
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
    matriz = confusion_matrix(y_real, y_pred, labels=ORDEM_CLASSE)
    return pd.DataFrame(matriz,
                        index=[f"Real {c}" for c in ORDEM_CLASSE],
                        columns=[f"Prev. {c}" for c in ORDEM_CLASSE])


def _pipeline(hiperparametros):
    modelo = criar_pipeline("balanced")
    modelo.set_params(**{f"modelo__{k}": v for k, v in hiperparametros.items()})
    return modelo


def avaliar_configuracao(nome, hiperparametros, X_train, X_test,
                         y_train, y_test):
    notas = cross_val_score(_pipeline(hiperparametros), X_train, y_train,
                            cv=CV, scoring=SCORING, n_jobs=-1)

    modelo = _pipeline(hiperparametros)
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    print(f"\n{'=' * 60}\nConfiguração: {nome}\n{'=' * 60}")
    print("Hiperparâmetros usados:")
    for chave, valor in hiperparametros.items():
        print(f"  {chave}: {valor}")
    print("  class_weight: balanced")

    f1_teste = f1_score(y_test, y_pred, average="macro")
    print(f"\nF1 macro na validação cruzada: {notas.mean():.4f} "
          f"(desvio {notas.std():.4f})")
    print(f"F1 macro no teste: {f1_teste:.4f}")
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
              "F1 macro (teste)": f1_teste,
              "Acurácia (teste)": accuracy_score(y_test, y_pred)}
    for classe, r in zip(ORDEM_CLASSE, recalls):
        resumo[f"Recall {classe}"] = r
    return modelo, resumo


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    modelos, resumos = {}, []
    for nome, hiperparametros in _configuracoes().items():
        modelos[nome], resumo = avaliar_configuracao(
            nome, hiperparametros, X_train, X_test, y_train, y_test)
        resumos.append(resumo)

    comparacao = pd.DataFrame(resumos).set_index("Configuração")
    print(f"\n{'=' * 60}\nComparação das configurações\n{'=' * 60}")
    print(comparacao.to_string(float_format="%.4f"))

    escolhida = comparacao["F1 macro (CV)"].idxmax()
    print(f"\nConfiguração escolhida (maior F1 macro na validação cruzada): "
          f"{escolhida}")

    joblib.dump(modelos[escolhida], ARQUIVO_MODELO)
    print(f"Modelo salvo em {ARQUIVO_MODELO.name}")


    pasta = Path(__file__).resolve().parent
    comparacao.to_csv(pasta / "comparacao_configuracoes.csv", encoding="utf-8")
    pd.DataFrame({"real": pd.Series(y_test).to_numpy(),
                      "previsto": modelos[escolhida].predict(X_test)}
                     ).to_csv(pasta / "predicoes_teste.csv", index=False,
                              encoding="utf-8")

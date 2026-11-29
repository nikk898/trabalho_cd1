import json
import sys
from pathlib import Path

PASTA_KNN = Path(__file__).resolve().parents[1] / "pre-processing" / "knn"
sys.path.insert(0, str(PASTA_KNN))

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import cross_val_score

from comum import CV, SCORING, carregar_treino_teste
from desbalanceamento import criar_pipeline
from tipagens import ORDEM_CLASSE

ARQUIVO_HIPERPARAMETROS = PASTA_KNN / "melhores_hiperparametros.json"
ARQUIVO_MODELO = Path(__file__).resolve().parent / "modelo_final.joblib"

PADRAO = {
    "n_vizinhos": 5,
    "pesos": "uniform",
    "metrica": "euclidean",
    "k_atributos": 20,
    "amostragem": "nenhuma",
    "transformacoes": True,
}


def criar_modelo(h):
    modelo = criar_pipeline(
        estrategia=None if h["amostragem"] == "nenhuma" else h["amostragem"],
        pesos=h["pesos"],
        n_vizinhos=h["n_vizinhos"],
        k_atributos=h["k_atributos"],
        metrica=h["metrica"],
    )
    modelo.set_params(transformacao__log=h["transformacoes"],
                      transformacao__winsorizar=h["transformacoes"],
                      transformacao__sem_aprovacao=h["transformacoes"])
    return modelo


def avaliar(nome, h, X_train, X_test, y_train, y_test):
    print("=" * 60)
    print(f"Configuração: {nome}")
    print("=" * 60)
    print("Hiperparâmetros usados:")
    for chave, valor in h.items():
        print(f"  {chave}: {valor}")

    f1_cv = cross_val_score(criar_modelo(h), X_train, y_train, cv=CV,
                            scoring=SCORING)

    modelo = criar_modelo(h)
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    f1_teste = f1_score(y_test, y_pred, average="macro")
    acuracia = accuracy_score(y_test, y_pred)
    print(f"\nF1 macro na validação cruzada: {f1_cv.mean():.4f} "
          f"(desvio {f1_cv.std():.4f})")
    print(f"F1 macro no teste: {f1_teste:.4f}")
    print(f"Acurácia no teste: {acuracia:.4f}")

    precisao, recall, f1, alunos = precision_recall_fscore_support(
        y_test, y_pred, labels=ORDEM_CLASSE, zero_division=0)
    por_classe = pd.DataFrame({"Precisão": precisao, "Recall": recall,
                               "F1": f1, "Alunos": alunos},
                              index=ORDEM_CLASSE)
    print("\nMétricas por classe:")
    print(por_classe.to_string(float_format="%.4f"))

    matriz = pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=ORDEM_CLASSE),
        index=[f"Real {c}" for c in ORDEM_CLASSE],
        columns=[f"Prev. {c}" for c in ORDEM_CLASSE])
    print("\nMatriz de confusão (linhas = real, colunas = previsto):")
    print(matriz.to_string())
    print()

    resumo = {
        "F1 macro (CV)": f1_cv.mean(),
        "Desvio (CV)": f1_cv.std(),
        "F1 macro (teste)": f1_teste,
        "Acurácia (teste)": acuracia,
    }
    for classe, r in zip(ORDEM_CLASSE, recall):
        resumo[f"Recall {classe}"] = r
    return modelo, resumo


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()
    melhor = json.loads(ARQUIVO_HIPERPARAMETROS.read_text(encoding="utf-8"))

    configuracoes = {"Padrão": PADRAO, "Melhor da grade": melhor}
    modelos, resumos = {}, {}
    for nome, h in configuracoes.items():
        modelos[nome], resumos[nome] = avaliar(nome, h, X_train, X_test,
                                               y_train, y_test)

    print("=" * 60)
    print("Comparação das configurações")
    print("=" * 60)
    comparacao = pd.DataFrame(resumos).T
    comparacao.index.name = "Configuração"
    print(comparacao.to_string(float_format="%.4f"))

    escolhida = comparacao["F1 macro (CV)"].idxmax()
    joblib.dump(modelos[escolhida], ARQUIVO_MODELO)
    print(f"\nConfiguração escolhida (maior F1 macro na validação cruzada): "
          f"{escolhida}")
    print(f"Modelo salvo em {ARQUIVO_MODELO.name}")


    pasta = Path(__file__).resolve().parent
    comparacao.to_csv(pasta / "comparacao_configuracoes.csv", encoding="utf-8")
    pd.DataFrame({"real": pd.Series(y_test).to_numpy(),
                      "previsto": modelos[escolhida].predict(X_test)}
                     ).to_csv(pasta / "predicoes_teste.csv", index=False,
                              encoding="utf-8")

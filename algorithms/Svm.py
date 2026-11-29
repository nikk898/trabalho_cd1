import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score

PASTA_SVM = Path(__file__).resolve().parents[1] / "pre-processing" / "svm"
sys.path.insert(0, str(PASTA_SVM))

from comum import carregar_treino_teste
from desbalanceamento import criar_pipeline
from tipagens import ORDEM_CLASSE

ARQUIVO_HIPERPARAMETROS = PASTA_SVM / "melhores_hiperparametros.json"
ARQUIVO_MODELO_FINAL = Path(__file__).resolve().parent / "modelo_final.joblib"


def criar_modelo(h):
    return criar_pipeline(
        estrategia=None,
        class_weight=h["class_weight"],
        kernel=h["kernel"],
        C=h["C"],
        gamma=h["gamma"],
        k_atributos=h["k_atributos"],
    )


def avaliar_configuracao(nome, h, X_train, y_train, X_test, y_test):
    print("===================================================================================")
    print(f"Configuração: {nome}")
    print("===================================================================================")
    print("Hiperparâmetros usados:")
    for chave, valor in h.items():
        print(f"  {chave}: {valor}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores_cv = cross_val_score(
        criar_modelo(h), X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1
    )
    f1_cv_media = scores_cv.mean()
    f1_cv_desvio = scores_cv.std()

    modelo = criar_modelo(h)
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    f1_teste = f1_score(y_test, y_pred, average="macro")
    acuracia_teste = accuracy_score(y_test, y_pred)

    print(f"\nF1 macro na validação cruzada: {f1_cv_media:.4f} (desvio {f1_cv_desvio:.4f})")
    print(f"F1 macro no teste: {f1_teste:.4f}")
    print(f"Acurácia no teste: {acuracia_teste:.4f}")


    precisao, recall, f1_classe, suporte = precision_recall_fscore_support(
        y_test, y_pred, labels=ORDEM_CLASSE
    )
    df_metricas = pd.DataFrame(
        {
            "Precisão": np.round(precisao, 4),
            "Recall": np.round(recall, 4),
            "F1": np.round(f1_classe, 4),
            "Alunos": suporte,
        },
        index=ORDEM_CLASSE,
    )
    print("\nMétricas por classe:")
    print(df_metricas.to_string(float_format=lambda x: f"{x:.4f}"))


    matriz = pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=ORDEM_CLASSE),
        index=[f"Real {c}" for c in ORDEM_CLASSE],
        columns=[f"Prev. {c}" for c in ORDEM_CLASSE],
    )
    print("\nMatriz de confusão (linhas = real, colunas = previsto):")
    print(matriz.to_string())
    print()


    recalls_dict = dict(zip(ORDEM_CLASSE, recall))
    resumo = {
        "F1 macro (CV)": f1_cv_media,
        "Desvio (CV)": f1_cv_desvio,
        "F1 macro (teste)": f1_teste,
        "Acurácia (teste)": acuracia_teste,
        "Recall Dropout": recalls_dict["Dropout"],
        "Recall Enrolled": recalls_dict["Enrolled"],
        "Recall Graduate": recalls_dict["Graduate"],
    }

    return modelo, resumo


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    config_padrao = {
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "class_weight": None,
        "k_atributos": "all",
    }

    config_melhor = json.loads(ARQUIVO_HIPERPARAMETROS.read_text(encoding="utf-8"))

    modelo_padrao, resumo_padrao = avaliar_configuracao(
        "Padrão", config_padrao, X_train, y_train, X_test, y_test
    )
    modelo_melhor, resumo_melhor = avaliar_configuracao(
        "Melhor da grade", config_melhor, X_train, y_train, X_test, y_test
    )

    print("===================================================================================")
    print("Comparação das configurações")
    print("===================================================================================")
    df_comparacao = pd.DataFrame.from_dict(
        {"Padrão": resumo_padrao, "Melhor da grade": resumo_melhor},
        orient="index",
    )
    df_comparacao.index.name = "Configuração"
    print(df_comparacao.to_string(float_format=lambda x: f"{x:.4f}"))

    if resumo_melhor["F1 macro (CV)"] >= resumo_padrao["F1 macro (CV)"]:
        escolhida = "Melhor da grade"
        modelo_escolhido = modelo_melhor
    else:
        escolhida = "Padrão"
        modelo_escolhido = modelo_padrao

    print(f"\nConfiguração escolhida (maior F1 macro na validação cruzada): {escolhida}")
    joblib.dump(modelo_escolhido, ARQUIVO_MODELO_FINAL)
    print(f"Modelo salvo em {ARQUIVO_MODELO_FINAL.name}")


    pasta = Path(__file__).resolve().parent
    df_comparacao.to_csv(pasta / "comparacao_configuracoes.csv", encoding="utf-8")
    pd.DataFrame({"real": pd.Series(y_test).to_numpy(),
                    "previsto": modelo_escolhido.predict(X_test)}
                     ).to_csv(pasta / "predicoes_teste.csv", index=False,
                              encoding="utf-8")

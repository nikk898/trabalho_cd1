import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "pre-processing" / "geral"))
sys.path.append(str(RAIZ / "pre-processing" / "random_forest"))

from divisao_treino_teste import carregar_treino_teste
from tipagens import ORDEM_CLASSE

from hiperparametros import (ARQUIVO_RESULTADO,
                             criar_pipeline)

ARQUIVO_MODELO = Path(__file__).resolve().parent / "modelo_final.joblib"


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


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()
    salvo = carregar_hiperparametros()
    hiperparametros = salvo["hiperparametros"]

    modelo = criar_pipeline(**hiperparametros)
    modelo.set_params(modelo__n_jobs=-1)
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    print("Hiperparâmetros usados:")
    for nome, valor in hiperparametros.items():
        print(f"  {nome}: {valor}")

    f1_teste = f1_score(y_test, y_pred, average="macro")
    print(f"\nF1 macro na validação cruzada: {salvo['f1_macro_cv']:.4f}")
    print(f"F1 macro no teste: {f1_teste:.4f}")
    print(f"Acurácia no teste: {accuracy_score(y_test, y_pred):.4f}")

    print("\nMétricas por classe:")
    print(metricas_por_classe(y_test, y_pred).to_string(float_format="%.4f"))

    print("\nMatriz de confusão (linhas = real, colunas = previsto):")
    print(matriz_confusao(y_test, y_pred).to_string())

    joblib.dump(modelo, ARQUIVO_MODELO)
    print(f"\nModelo salvo em {ARQUIVO_MODELO.name}")

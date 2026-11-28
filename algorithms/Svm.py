# Código final do SVM


import json
import sys
from pathlib import Path

PASTA_SVM = Path(__file__).resolve().parents[1] / "pre-processing" / "svm"
sys.path.insert(0, str(PASTA_SVM))

import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score)

from comum import carregar_treino_teste  # noqa: E402
from desbalanceamento import criar_pipeline  # noqa: E402
from tipagens import ORDEM_CLASSE  # noqa: E402

ARQUIVO_HIPERPARAMETROS = PASTA_SVM / "melhores_hiperparametros.json"


def criar_modelo(h):
    return criar_pipeline(
        estrategia=None,
        class_weight=h["class_weight"],
        kernel=h["kernel"],
        C=h["C"],
        gamma=h["gamma"],
        k_atributos=h["k_atributos"],
    )


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()
    h = json.loads(ARQUIVO_HIPERPARAMETROS.read_text(encoding="utf-8"))

    print("Hiperparâmetros (de hiperparametros.py):")
    for nome, valor in h.items():
        print(f"  {nome}: {valor}")

    modelo = criar_modelo(h)
    modelo.fit(X_train, y_train)      
    y_pred = modelo.predict(X_test)

    print(f"\nTreino: {len(X_train)} registros | Teste: {len(X_test)} registros")
    print(f"\nF1 macro (teste): {f1_score(y_test, y_pred, average='macro'):.4f}")
    print(f"Acurácia (teste): {accuracy_score(y_test, y_pred):.4f}")

    print("\nPrecisão, recall e F1 por classe:")
    print(classification_report(y_test, y_pred, labels=ORDEM_CLASSE,
                                digits=4))

    matriz = pd.DataFrame(confusion_matrix(y_test, y_pred,
                                           labels=ORDEM_CLASSE),
                          index=[f"real {c}" for c in ORDEM_CLASSE],
                          columns=[f"prev. {c}" for c in ORDEM_CLASSE])
    print("Matriz de confusão:")
    print(matriz.to_string

# Avaliação final do KNN no conjunto de teste.
# Só rodar quando todos os modelos estiverem prontos: o teste é usado uma vez.
import json
import sys
from pathlib import Path

PASTA_KNN = Path(__file__).resolve().parents[1] / "pre-processing" / "knn"
sys.path.insert(0, str(PASTA_KNN))

import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score)

from comum import carregar_treino_teste  # noqa: E402
from desbalanceamento import criar_pipeline  # noqa: E402
from tipagens import ORDEM_CLASSE  # noqa: E402

ARQUIVO_HIPERPARAMETROS = PASTA_KNN / "melhores_hiperparametros.json"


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


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()
    h = json.loads(ARQUIVO_HIPERPARAMETROS.read_text(encoding="utf-8"))

    print("Hiperparâmetros (de hiperparametros.py):")
    for nome, valor in h.items():
        print(f"  {nome}: {valor}")

    modelo = criar_modelo(h)
    modelo.fit(X_train, y_train)      # ajusta no treino inteiro
    y_pred = modelo.predict(X_test)   # teste usado só aqui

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
    print(matriz.to_string())

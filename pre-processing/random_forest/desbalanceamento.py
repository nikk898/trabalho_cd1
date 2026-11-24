import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

sys.path.append(str(Path(__file__).resolve().parent.parent / "geral"))

from divisao_treino_teste import (CV, RANDOM_STATE,
                                  carregar_treino_teste)
from tipagens import ORDEM_CLASSE

from codificacao import criar_codificador
from redundancia import DUPLICATAS_EXATAS

METRICAS = {"F1 macro": "f1_macro"}
for _classe in ORDEM_CLASSE:
    METRICAS[f"Recall {_classe}"] = make_scorer(
        recall_score, labels=[_classe], average="macro")


def criar_pipeline():
    return Pipeline([
        ("codificacao", criar_codificador(DUPLICATAS_EXATAS)),
        ("modelo", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    print("Distribuição das classes no treino:")
    for classe, n in y_train.value_counts().reindex(ORDEM_CLASSE).items():
        print(f"  {classe}: {n} ({100 * n / len(y_train):.1f}%)")

    pesos = compute_class_weight("balanced", classes=np.array(ORDEM_CLASSE),
                                 y=y_train)
    print("\nPeso de cada classe (class_weight='balanced'):")
    for classe, peso in zip(ORDEM_CLASSE, pesos):
        print(f"  {classe}: {peso:.2f}")

    res = cross_validate(criar_pipeline(), X_train, y_train, cv=CV,
                         scoring=METRICAS)

    print("\nResultado (validação cruzada, 5 folds):")
    for metrica in METRICAS:
        notas = res[f"test_{metrica}"]
        print(f"  {metrica}: {notas.mean():.4f} (desvio {notas.std():.4f})")

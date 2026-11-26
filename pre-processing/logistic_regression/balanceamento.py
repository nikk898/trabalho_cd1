import sys
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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


def criar_pipeline(class_weight="balanced"):
    return Pipeline([
        ("codificacao", criar_codificador(DUPLICATAS_EXATAS)),
        ("imputacao", SimpleImputer(strategy="median")),
        ("modelo", LogisticRegression(
            class_weight=class_weight,
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])


def avaliar(rotulo, class_weight, X_train, y_train):
    res = cross_validate(criar_pipeline(class_weight), X_train, y_train,
                         cv=CV, scoring=METRICAS)
    print(f"\n{rotulo}:")
    for metrica in METRICAS:
        notas = res[f"test_{metrica}"]
        print(f"  {metrica}: {notas.mean():.4f} (desvio {notas.std():.4f})")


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

    print("\nResultados (validação cruzada, 5 folds):")
    avaliar("Sem pesos (linha de base)", None, X_train, y_train)
    avaliar("class_weight='balanced'", "balanced", X_train, y_train)

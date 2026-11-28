import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from comum import (BINARIOS_SVM, CV, NOMINAIS, NUMERICOS, RANDOM_STATE,
                   SCORING, carregar_treino_teste)


def preprocessador(padronizar=True):
    numericos = [("imputar", SimpleImputer(strategy="mean"))]
    if padronizar:
        numericos.append(("zscore", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numericos), NUMERICOS),
        ("bin", "passthrough", BINARIOS_SVM),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         NOMINAIS),
    ])


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    imputar = SimpleImputer(strategy="mean").fit(X_train[NUMERICOS])
    antes = pd.DataFrame(imputar.transform(X_train[NUMERICOS]),
                         columns=NUMERICOS)
    scaler = StandardScaler().fit(antes)
    depois_treino = scaler.transform(antes)
    depois_teste = scaler.transform(pd.DataFrame(
        imputar.transform(X_test[NUMERICOS]), columns=NUMERICOS))

    print("Padronização z-score (média e desvio calculados só no treino):")
    print(f"  Atributos padronizados: {len(NUMERICOS)}")
    print(f"  Mantidos em 0/1 (binários e indicadores): {len(BINARIOS_SVM)}")
    print(f"  Nominais (vão para o one-hot): {len(NOMINAIS)}")

    print(f"\nTreino DEPOIS: média máx |x| = "
          f"{np.abs(depois_treino.mean(axis=0)).max():.3f}, desvio de "
          f"{depois_treino.std(axis=0).min():.3f} a "
          f"{depois_treino.std(axis=0).max():.3f}")
    print(f"Teste DEPOIS (com média e desvio do treino): média de "
          f"{depois_teste.mean(axis=0).min():.3f} a "
          f"{depois_teste.mean(axis=0).max():.3f}, desvio de "
          f"{depois_teste.std(axis=0).min():.3f} a "
          f"{depois_teste.std(axis=0).max():.3f}")

    print("\nSVM (kernel='rbf', C=1.0) com one-hot, validação cruzada de 5 folds no treino:")
    for padronizar in (False, True):
        modelo = Pipeline([
            ("prep", preprocessador(padronizar)),
            ("svm", SVC(kernel="rbf", C=1.0, gamma="scale",
                        random_state=RANDOM_STATE)),
        ])
        f1 = cross_val_score(modelo, X_train, y_train, cv=CV, scoring=SCORING)
        rotulo = "Com z-score" if padronizar else "Sem z-score"
        print(f"  {rotulo}: F1 macro = {f1.mean():.4f} "
              f"(desvio {f1.std():.4f})")

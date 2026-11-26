import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from comum import (BINARIOS_KNN, CV, NOMINAIS, NUMERICOS, SCORING,
                   carregar_treino_teste)


def preprocessador(padronizar=True):
    numericos = [("imputar", SimpleImputer(strategy="mean"))]
    if padronizar:
        numericos.append(("zscore", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numericos), NUMERICOS),
        ("bin", "passthrough", BINARIOS_KNN),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         NOMINAIS),
    ])


def peso_na_distancia(X):
    var = np.var(X, axis=0)
    return var / var.sum()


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
    print(f"  Mantidos em 0/1 (binários e indicadores): {len(BINARIOS_KNN)}")
    print(f"  Nominais (vão para o one-hot): {len(NOMINAIS)}")

    stats = pd.DataFrame({"média": antes.mean(), "desvio": antes.std(ddof=0),
                          "mín": antes.min(), "máx": antes.max()})
    print("\nEstatísticas do treino ANTES:")
    print(stats.round(3).to_string())

    print(f"\nTreino DEPOIS: média máx |x| = "
          f"{np.abs(depois_treino.mean(axis=0)).max():.3f}, desvio de "
          f"{depois_treino.std(axis=0).min():.3f} a "
          f"{depois_treino.std(axis=0).max():.3f}")
    print(f"Teste DEPOIS (com média e desvio do treino): média de "
          f"{depois_teste.mean(axis=0).min():.3f} a "
          f"{depois_teste.mean(axis=0).max():.3f}, desvio de "
          f"{depois_teste.std(axis=0).min():.3f} a "
          f"{depois_teste.std(axis=0).max():.3f}")
    print("  (não é exatamente 0 e 1 no teste, porque ele não foi usado "
          "no ajuste)")

    peso_antes = pd.Series(peso_na_distancia(antes.to_numpy()), NUMERICOS)
    peso_depois = pd.Series(peso_na_distancia(depois_treino), NUMERICOS)
    print("\nPeso de cada atributo na distância (3 maiores):")
    print("  ANTES:")
    for col, p in peso_antes.nlargest(3).items():
        print(f"    {col}: {100 * p:.1f}%")
    print(f"  DEPOIS: todos com {100 / len(NUMERICOS):.1f}%")

    print("\nKNN (k=5) com one-hot, validação cruzada de 5 folds no treino:")
    for padronizar in (False, True):
        modelo = Pipeline([
            ("prep", preprocessador(padronizar)),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ])
        f1 = cross_val_score(modelo, X_train, y_train, cv=CV, scoring=SCORING)
        rotulo = "Com z-score" if padronizar else "Sem z-score"
        print(f"  {rotulo}: F1 macro = {f1.mean():.4f} "
              f"(desvio {f1.std():.4f})")

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from comum import (BINARIOS_KNN, CV, NOMINAIS, NUMERICOS, SCORING,
                   carregar_treino_teste)


def criar_preprocessador(remover=(), extras=(), extras_numericos=()):
    remover = list(remover)
    numericos = [c for c in NUMERICOS + list(extras_numericos)
                 if c not in remover]
    binarios = [c for c in BINARIOS_KNN + list(extras) if c not in remover]
    nominais = [c for c in NOMINAIS if c not in remover]
    return ColumnTransformer([
        ("num", Pipeline([("imputar", SimpleImputer(strategy="mean")),
                          ("zscore", StandardScaler())]), numericos),
        ("bin", "passthrough", binarios),
        ("one_hot", OneHotEncoder(handle_unknown="ignore",
                                  sparse_output=False), nominais),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


def preprocessador_codigos():
    return ColumnTransformer([
        ("num", Pipeline([("imputar", SimpleImputer(strategy="mean")),
                          ("zscore", StandardScaler())]), NUMERICOS),
        ("bin", "passthrough", BINARIOS_KNN),
        ("codigos", Pipeline([("ordinal", OrdinalEncoder()),
                              ("zscore", StandardScaler())]), NOMINAIS),
    ])


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    prep = criar_preprocessador()
    X_train_cod = prep.fit_transform(X_train)
    X_test_cod = prep.transform(X_test)

    categorias = prep.named_transformers_["one_hot"].categories_
    print(f"Atributos antes: {X_train.shape[1]}")
    print(f"  Nominais codificados: {len(NOMINAIS)} -> "
          f"{sum(len(c) for c in categorias)} colunas one-hot")
    for col, cats in zip(NOMINAIS, categorias):
        print(f"    {col}: {len(cats)}")
    print(f"  Numéricos padronizados: {len(NUMERICOS)}")
    print(f"  Binários mantidos em 0/1: {len(BINARIOS_KNN)}")
    print(f"Atributos depois: {X_train_cod.shape[1]}")
    print(f"\nTreino: {X_train_cod.shape}")
    print(f"Teste: {X_test_cod.shape}")

    print("\nKNN (k=5), validação cruzada de 5 folds no treino:")
    for rotulo, p in (("Nominais como código numérico", preprocessador_codigos()),
                      ("Nominais com one-hot", criar_preprocessador())):
        modelo = Pipeline([("prep", p),
                           ("knn", KNeighborsClassifier(n_neighbors=5))])
        f1 = cross_val_score(modelo, X_train, y_train, cv=CV, scoring=SCORING)
        print(f"  {rotulo}: F1 macro = {f1.mean():.4f} "
              f"(desvio {f1.std():.4f})")

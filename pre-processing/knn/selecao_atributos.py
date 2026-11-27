from functools import partial

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from comum import CV, RANDOM_STATE, SCORING, carregar_treino_teste
from remocao_redundancia import (DERIVADOS, REMOVER_NACIONALIDADE,
                                 criar_pipeline_redundancia)

# Configuração base vinda das etapas anteriores
BASE = dict(remover=REMOVER_NACIONALIDADE, derivados=True)
VALORES_K = [10, 15, 20, 30, 45, 60, "all"]

info_mutua = partial(mutual_info_classif, random_state=RANDOM_STATE)


def criar_seletor(k="all", criterio="info_mutua"):
    funcao = info_mutua if criterio == "info_mutua" else f_classif
    return SelectKBest(funcao, k=k)


def avaliar(passos, X, y):
    modelo = Pipeline(passos + [("knn", KNeighborsClassifier(n_neighbors=5))])
    f1 = cross_val_score(modelo, X, y, cv=CV, scoring=SCORING)
    return f1.mean(), f1.std()


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    prep = criar_pipeline_redundancia(**BASE)
    X_prep = prep.fit_transform(X_train)
    print(f"Colunas depois das etapas anteriores: {X_prep.shape[1]}")

    ranking = pd.DataFrame({
        "info_mutua": info_mutua(X_prep, y_train),
        "F (ANOVA)": f_classif(X_prep, y_train)[0],
    }, index=X_prep.columns).sort_values("info_mutua", ascending=False)
    print("\n15 atributos com maior informação mútua com a classe (treino):")
    print(ranking.head(15).round(3).to_string())

    print("\nKNN (k=5) com os top-k atributos, validação cruzada de 5 folds")
    print("(a seleção é refeita dentro de cada fold, só com o treino do fold):")
    for criterio in ("info_mutua", "f_anova"):
        print(f"  Critério: {criterio}")
        for k in VALORES_K:
            media, desvio = avaliar(
                [("prep", criar_pipeline_redundancia(**BASE)),
                 ("selecao", criar_seletor(k, criterio))],
                X_train, y_train)
            print(f"    k = {k}: F1 macro = {media:.4f} (desvio {desvio:.4f})")

    # PCA só nos numéricos já padronizados (extração, não seleção)
    numericos = [c for c in X_prep.columns
                 if c in prep.named_steps["prep"].named_steps["prep"]
                 .transformers_[0][2]]
    outros = [c for c in X_prep.columns if c not in numericos]
    print(f"\nPCA nos {len(numericos)} numéricos padronizados "
          f"(binários e one-hot mantidos):")
    for variancia in (0.90, 0.95):
        pca = ColumnTransformer([
            ("pca", PCA(n_components=variancia, random_state=RANDOM_STATE),
             numericos),
            ("resto", "passthrough", outros),
        ])
        n_comp = PCA(n_components=variancia).fit(X_prep[numericos]).n_components_
        media, desvio = avaliar(
            [("prep", criar_pipeline_redundancia(**BASE)), ("pca", pca)],
            X_train, y_train)
        print(f"  {int(variancia * 100)}% da variância ({n_comp} componentes): "
              f"F1 macro = {media:.4f} (desvio {desvio:.4f})")

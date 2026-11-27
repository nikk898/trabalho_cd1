import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from comum import BINARIOS_KNN, CV, NUMERICOS, SCORING, carregar_treino_teste
from transformacao import criar_pipeline_transformado

LIMIAR = 0.7
TIPOS_PAREADOS = ["credited", "enrolled", "evaluations", "approved", "grade"]
PRIMEIRO_SEM = [f"Curricular units 1st sem ({t})" for t in TIPOS_PAREADOS]
DERIVADOS = ["Taxa de aprovacao 1st sem", "Taxa de aprovacao 2nd sem",
             "Variacao da nota", "Variacao de aprovadas"]

# Remoções testadas, cumulativas
REMOVER_NACIONALIDADE = ["Nacionality"]           # redundante com International
REMOVER_OCUPACAO = REMOVER_NACIONALIDADE + ["Father's occupation"]
REMOVER_SEMESTRES = REMOVER_OCUPACAO + PRIMEIRO_SEM


class Derivados(BaseEstimator, TransformerMixin):
    # Não aprende nada dos dados: só calcula razões e diferenças.
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for sem in ("1st", "2nd"):
            p = f"Curricular units {sem} sem"
            inscritas = X[f"{p} (enrolled)"]
            X[f"Taxa de aprovacao {sem} sem"] = np.where(
                inscritas > 0, X[f"{p} (approved)"] / inscritas.where(inscritas > 0, 1), 0.0)
        # fillna(0): nota 0 pode ter virado NaN em transformacao.py
        X["Variacao da nota"] = (X["Curricular units 2nd sem (grade)"].fillna(0)
                                 - X["Curricular units 1st sem (grade)"].fillna(0))
        X["Variacao de aprovadas"] = (X["Curricular units 2nd sem (approved)"]
                                      - X["Curricular units 1st sem (approved)"])
        return X


def criar_pipeline_redundancia(remover=(), derivados=False, **opcoes):
    passos = []
    if derivados:
        passos.append(("derivados", Derivados()))
    passos.append(("prep", criar_pipeline_transformado(
        remover=remover,
        extras_numericos=DERIVADOS if derivados else (),
        **opcoes)))
    return Pipeline(passos)


def pares_correlacionados(X):
    df = X[NUMERICOS + BINARIOS_KNN].copy()
    df["Nacionality"] = (X["Nacionality"] == "Outra").astype("int64")
    corr = df.corr(method="pearson")
    pares = []
    colunas = corr.columns
    for i in range(len(colunas)):
        for j in range(i + 1, len(colunas)):
            r = corr.iloc[i, j]
            if abs(r) > LIMIAR:
                pares.append((colunas[i], colunas[j], r))
    return sorted(pares, key=lambda p: -abs(p[2]))


def v_de_cramer(a, b):
    tabela = pd.crosstab(a, b).to_numpy()
    n = tabela.sum()
    esperado = np.outer(tabela.sum(1), tabela.sum(0)) / n
    qui2 = ((tabela - esperado) ** 2 / esperado).sum()
    return np.sqrt(qui2 / (n * (min(tabela.shape) - 1)))


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    print(f"Pares com |Pearson| > {LIMIAR} (treino):")
    for a, b, r in pares_correlacionados(X_train):
        print(f"  {a} x {b}: {r:.2f}")
    v = v_de_cramer(X_train["Mother's occupation"],
                    X_train["Father's occupation"])
    print(f"\nMother's x Father's occupation (V de Cramér, nominais "
          f"agrupados): {v:.2f}")

    print("\nKNN (k=5), validação cruzada de 5 folds no treino:")
    variantes = [
        ("Todos os atributos", dict()),
        ("Sem Nacionality", dict(remover=REMOVER_NACIONALIDADE)),
        ("Sem Nacionality e Father's occupation",
         dict(remover=REMOVER_OCUPACAO)),
        ("Acima + 1º semestre trocado por derivados",
         dict(remover=REMOVER_SEMESTRES, derivados=True)),
        ("Todos + derivados (sem remover nada)", dict(derivados=True)),
    ]
    for rotulo, opcoes in variantes:
        prep = criar_pipeline_redundancia(**opcoes)
        modelo = Pipeline([("prep", prep),
                           ("knn", KNeighborsClassifier(n_neighbors=5))])
        f1 = cross_val_score(modelo, X_train, y_train, cv=CV, scoring=SCORING)
        n_colunas = prep.fit_transform(X_train).shape[1]
        print(f"  {rotulo} ({n_colunas} colunas): F1 macro = "
              f"{f1.mean():.4f} (desvio {f1.std():.4f})")

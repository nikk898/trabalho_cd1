import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from comum import BINARIOS_SVM, CV, NUMERICOS, RANDOM_STATE, SCORING, carregar_treino_teste
from transformacao import criar_pipeline_transformado

LIMIAR = 0.7
TIPOS_PAREADOS = ["credited", "enrolled", "evaluations", "approved", "grade"]
PRIMEIRO_SEM = [f"Curricular units 1st sem ({t})" for t in TIPOS_PAREADOS]
DERIVADOS = ["Taxa de aprovacao 1st sem", "Taxa de aprovacao 2nd sem",
             "Variacao da nota", "Variacao de aprovadas"]

REMOVER_NACIONALIDADE = ["Nacionality"]
REMOVER_OCUPACAO = REMOVER_NACIONALIDADE + ["Father's occupation"]
REMOVER_SEMESTRES = REMOVER_OCUPACAO + PRIMEIRO_SEM


class Derivados(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for sem in ("1st", "2nd"):
            p = f"Curricular units {sem} sem"
            inscritas = X[f"{p} (enrolled)"]
            X[f"Taxa de aprovacao {sem} sem"] = np.where(
                inscritas > 0, X[f"{p} (approved)"] / inscritas.where(inscritas > 0, 1), 0.0)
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


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    print("SVM (kernel='rbf', C=1.0), validação cruzada de 5 folds no treino:")
    variantes = [
        ("Todos os atributos", dict()),
        ("Sem Nacionalidade", dict(remover=REMOVER_NACIONALIDADE)),
        ("Sem Nacionalidade e Profissão do pai",
         dict(remover=REMOVER_OCUPACAO)),
        ("Acima + 1º semestre trocado por derivados",
         dict(remover=REMOVER_SEMESTRES, derivados=True)),
        ("Todos + derivados (sem remover nada)", dict(derivados=True)),
    ]
    for rotulo, opcoes in variantes:
        prep = criar_pipeline_redundancia(**opcoes)
        modelo = Pipeline([("prep", prep),
                           ("svm", SVC(kernel="rbf", C=1.0, gamma="scale",
                                       random_state=RANDOM_STATE))])
        f1 = cross_val_score(modelo, X_train, y_train, cv=CV, scoring=SCORING)
        n_colunas = prep.fit_transform(X_train).shape[1]
        print(f"  {rotulo} ({n_colunas} colunas): F1 macro = "
              f"{f1.mean():.4f} (desvio {f1.std():.4f})")

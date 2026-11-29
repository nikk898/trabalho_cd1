from functools import partial

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NOMINAIS = ["Marital status", "Application mode", "Course",
            "Previous qualification", "Nacionality",
            "Mother's occupation", "Father's occupation"]
QUALIFICACOES = ["Mother's qualification", "Father's qualification"]
NUMERICAS = (
    ["Application order", "Age at enrollment", "Previous qualification (grade)",
     "Admission grade", "Unemployment rate", "Inflation rate", "GDP"]
    + [f"Curricular units {s} sem ({t})" for s in ("1st", "2nd")
       for t in ("credited", "enrolled", "evaluations", "approved",
                 "without evaluations")]
    + [f"Curricular units {s} sem (grade)" for s in ("1st", "2nd")]
)


class OneHotReferenciaMaisFrequente(BaseEstimator, TransformerMixin):
    """One-hot que remove, por coluna, a categoria mais frequente do treino.
    Categoria nova na predição vira tudo 0 (= referência)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X).astype(str)
        self.colunas_ = list(X.columns)
        referencias = [X[c].value_counts().idxmax() for c in self.colunas_]
        self.referencias_ = dict(zip(self.colunas_, referencias))
        self.enc_ = OneHotEncoder(
            categories=[sorted(X[c].unique()) for c in self.colunas_],
            drop=referencias, handle_unknown="ignore", sparse_output=False,
        ).fit(X)
        return self

    def transform(self, X):
        return self.enc_.transform(pd.DataFrame(X)[self.colunas_].astype(str))

    def get_feature_names_out(self, input_features=None):
        return self.enc_.get_feature_names_out(self.colunas_)


def _para_numerico(X):
    """Níveis ordinais (inclusive category) -> float."""
    return pd.DataFrame(X).apply(lambda s: pd.to_numeric(s.astype(str))).astype(float)


def _selecionar_colunas(X, lista, excluir):
    """Colunas de `lista` que existem em X e não foram descartadas."""
    return [c for c in lista if c in X.columns and c not in excluir]


def _selecionar(lista, excluir):
    """Seletor picklável (partial em vez de lambda)."""
    return partial(_selecionar_colunas, lista=lista, excluir=excluir)


def _descartar(X, duplicatas):
    """Colunas duplicadas a descartar que existem em X."""
    return [c for c in duplicatas if c in X.columns]


def criar_codificador(duplicatas=()):
    duplicatas = set(duplicatas or ())
    ordinais = Pipeline([
        ("numerico", FunctionTransformer(_para_numerico, feature_names_out="one-to-one")),
        ("imputar", SimpleImputer(strategy="mean")),
        ("z", StandardScaler()),
    ])
    return ColumnTransformer(
        [
            ("descartar", "drop", partial(_descartar, duplicatas=duplicatas)),
            ("nominais", OneHotReferenciaMaisFrequente(), _selecionar(NOMINAIS, duplicatas)),
            ("qualificacoes", ordinais, _selecionar(QUALIFICACOES, duplicatas)),
            ("numericas", StandardScaler(), _selecionar(NUMERICAS, duplicatas)),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

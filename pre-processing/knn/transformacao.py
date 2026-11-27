import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from codificacao import criar_preprocessador
from comum import CV, SCORING, carregar_treino_teste

IDADE = "Age at enrollment"
ASSIMETRICOS = [f"Curricular units {sem} sem ({tipo})"
                for sem in ("1st", "2nd")
                for tipo in ("credited", "without evaluations")]
NOTAS = [f"Curricular units {sem} sem (grade)" for sem in ("1st", "2nd")]
INDICADORES_SEM_APROVACAO = [f"{n} sem aprovacao" for n in NOTAS]


class Transformacao(BaseEstimator, TransformerMixin):
    def __init__(self, log=True, winsorizar=True, sem_aprovacao=True,
                 percentil=0.99):
        self.log = log
        self.winsorizar = winsorizar
        self.sem_aprovacao = sem_aprovacao
        self.percentil = percentil

    def fit(self, X, y=None):
        self.teto_idade_ = X[IDADE].quantile(self.percentil) 
        return self

    def transform(self, X):
        X = X.copy()
        if self.winsorizar:
            X[IDADE] = X[IDADE].clip(upper=self.teto_idade_)
        if self.log:
            X[ASSIMETRICOS] = np.log1p(X[ASSIMETRICOS])
        for nota, indicador in zip(NOTAS, INDICADORES_SEM_APROVACAO):
            zero = X[nota] == 0
            X[indicador] = zero.astype("int64")
            if self.sem_aprovacao:
                X.loc[zero, nota] = np.nan 
        return X


def criar_pipeline_transformado(remover=(), extras_numericos=(), **opcoes):
    t = Transformacao(**opcoes)
    remover = list(remover)
    if not t.sem_aprovacao:
        remover += INDICADORES_SEM_APROVACAO
    return Pipeline([
        ("transformacao", t),
        ("prep", criar_preprocessador(remover=remover,
                                      extras=INDICADORES_SEM_APROVACAO,
                                      extras_numericos=extras_numericos)),
    ])


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    t = Transformacao().fit(X_train)
    print("Winsorização da idade (teto no percentil 99 do treino):")
    print(f"  Teto: {t.teto_idade_:.0f} anos")
    print(f"  Treino: {(X_train[IDADE] > t.teto_idade_).sum()} alunos "
          f"acima do teto (máx {X_train[IDADE].max()})")
    print(f"  Teste: {(X_test[IDADE] > t.teto_idade_).sum()} alunos "
          f"acima do teto (máx {X_test[IDADE].max()})")

    print("\nlog1p nas contagens assimétricas (assimetria antes -> depois):")
    for col in ASSIMETRICOS:
        print(f"  {col}: {X_train[col].skew():.2f} -> "
              f"{np.log1p(X_train[col]).skew():.2f}")

    print("\nNota semestral igual a 0 (treino):")
    for sem in ("1st", "2nd"):
        p = f"Curricular units {sem} sem"
        zero = X_train[f"{p} (grade)"] == 0
        print(f"  {sem}: {zero.sum()} alunos com nota 0")
        print(f"    com approved = 0: {(zero & (X_train[f'{p} (approved)'] == 0)).sum()}")
        print(f"    com evaluations = 0: {(zero & (X_train[f'{p} (evaluations)'] == 0)).sum()}")
        print(f"    com enrolled = 0: {(zero & (X_train[f'{p} (enrolled)'] == 0)).sum()}")
        dist = y_train[zero].value_counts(normalize=True)
        print("    classe: " + ", ".join(f"{c} {100 * v:.1f}%"
                                         for c, v in dist.items()))

    print("\nKNN (k=5), validação cruzada de 5 folds no treino:")
    variantes = [
        ("Sem transformação", dict(log=False, winsorizar=False,
                                   sem_aprovacao=False)),
        ("Só log1p", dict(log=True, winsorizar=False, sem_aprovacao=False)),
        ("Só winsorização", dict(log=False, winsorizar=True,
                                 sem_aprovacao=False)),
        ("Só indicador sem aprovação", dict(log=False, winsorizar=False,
                                            sem_aprovacao=True)),
        ("Todas", dict(log=True, winsorizar=True, sem_aprovacao=True)),
    ]
    for rotulo, opcoes in variantes:
        modelo = Pipeline([("prep", criar_pipeline_transformado(**opcoes)),
                           ("knn", KNeighborsClassifier(n_neighbors=5))])
        f1 = cross_val_score(modelo, X_train, y_train, cv=CV, scoring=SCORING)
        print(f"  {rotulo}: F1 macro = {f1.mean():.4f} "
              f"(desvio {f1.std():.4f})")

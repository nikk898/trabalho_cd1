
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geral"))

from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from comum import (BINARIOS_SVM, CV, NOMINAIS, NUMERICOS, RANDOM_STATE,
                   carregar_treino_teste)
from remocao_redundancia import DERIVADOS, REMOVER_NACIONALIDADE, Derivados
from selecao_atributos import criar_seletor
from tipagens import ORDEM_CLASSE
from transformacao import INDICADORES_SEM_APROVACAO, Transformacao

K_ATRIBUTOS = "all"

NUM = [c for c in NUMERICOS + DERIVADOS if c not in REMOVER_NACIONALIDADE]
BIN = BINARIOS_SVM + INDICADORES_SEM_APROVACAO
NOM = [c for c in NOMINAIS if c not in REMOVER_NACIONALIDADE]

METRICAS = {"F1 macro": "f1_macro"}
for _classe in ORDEM_CLASSE:
    METRICAS[f"Recall {_classe}"] = make_scorer(
        recall_score, labels=[_classe], average="macro")


def criar_amostrador(estrategia):
    if estrategia == "subamostragem":
        return RandomUnderSampler(random_state=RANDOM_STATE)
    if estrategia == "smotenc":
        return SMOTENC(categorical_features=BIN + NOM,
                       random_state=RANDOM_STATE)
    return "passthrough"


def criar_pipeline(estrategia=None, class_weight="balanced", kernel="rbf",
                   C=1.0, gamma="scale", k_atributos=K_ATRIBUTOS):
    escala = ColumnTransformer([
        ("num", Pipeline([("imputar", SimpleImputer(strategy="mean")),
                          ("zscore", StandardScaler())]), NUM),
        ("bin", "passthrough", BIN),
        ("nom", "passthrough", NOM),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    one_hot = ColumnTransformer([
        ("one_hot", OneHotEncoder(handle_unknown="ignore",
                                  sparse_output=False), NOM),
    ], remainder="passthrough", verbose_feature_names_out=False)
    return Pipeline([
        ("derivados", Derivados()),
        ("transformacao", Transformacao()),
        ("escala", escala),
        ("amostragem", criar_amostrador(estrategia)),
        ("one_hot", one_hot),
        ("selecao", criar_seletor(k_atributos, "info_mutua")),
        ("svm", SVC(kernel=kernel, C=C, gamma=gamma,
                    class_weight=class_weight, probability=False,
                    random_state=RANDOM_STATE)),
    ])


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    variantes = [
        ("Sem tratamento (class_weight=None)", None, None),
        ("class_weight='balanced'", None, "balanced"),
        ("Subamostragem (sem class_weight)", "subamostragem", None),
        ("SMOTENC (sem class_weight)", "smotenc", None),
    ]
    print("SVM (kernel='rbf', C=1.0), validação cruzada de 5 folds:")
    for rotulo, estrategia, cw in variantes:
        res = cross_validate(criar_pipeline(estrategia=estrategia, class_weight=cw),
                             X_train, y_train, cv=CV, scoring=METRICAS)
        print(f"  {rotulo}:")
        for metrica in METRICAS:
            notas = res[f"test_{metrica}"]
            print(f"    {metrica}: {notas.mean():.4f} "
                  f"(desvio {notas.std():.4f})")

import sys
from pathlib import Path

import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as PipelineImb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

sys.path.append(str(Path(__file__).resolve().parent.parent / "geral"))

from agrupamento_categorias import (INDICADORES_DESCONHECIDO,
                                    NOMINAIS_AGRUPADOS, ORDINAIS_AGRUPADOS)
from divisao_treino_teste import (CV, RANDOM_STATE,
                                  carregar_treino_teste)
from tipos_atributos import BINARIOS, ORDEM_CLASSE

from codificacao import criar_codificador
from redundancia import DUPLICATAS_EXATAS

N_ARVORES = 300

REMOVER = DUPLICATAS_EXATAS

METRICAS = {"F1 macro": "f1_macro"}
for _classe in ORDEM_CLASSE:
    METRICAS[f"Recall {_classe}"] = make_scorer(
        recall_score, labels=[_classe], average="macro")


def floresta(**kwargs):
    return RandomForestClassifier(n_estimators=N_ARVORES,
                                  random_state=RANDOM_STATE, n_jobs=-1,
                                  **kwargs)


def imputador_qualificacoes():
    return ColumnTransformer(
        [("imputar", SimpleImputer(strategy="most_frequent"),
          ORDINAIS_AGRUPADOS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def criar_estrategias():
    categoricas = (NOMINAIS_AGRUPADOS + BINARIOS + INDICADORES_DESCONHECIDO
                   + ORDINAIS_AGRUPADOS)

    return {
        "1. Sem tratamento": Pipeline([
            ("codificacao", criar_codificador(REMOVER)),
            ("modelo", floresta()),
        ]),
        "2. class_weight balanced": Pipeline([
            ("codificacao", criar_codificador(REMOVER)),
            ("modelo", floresta(class_weight="balanced")),
        ]),
        "3. class_weight balanced_subsample": Pipeline([
            ("codificacao", criar_codificador(REMOVER)),
            ("modelo", floresta(class_weight="balanced_subsample")),
        ]),
        "4. Balanced Random Forest": Pipeline([
            ("imputacao", imputador_qualificacoes()),
            ("codificacao", criar_codificador(REMOVER)),
            ("modelo", BalancedRandomForestClassifier(
                n_estimators=N_ARVORES, sampling_strategy="all",
                replacement=True, bootstrap=False,
                random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "5. SMOTENC": PipelineImb([
            ("imputacao", imputador_qualificacoes()),
            ("smotenc", SMOTENC(categorical_features=categoricas,
                                random_state=RANDOM_STATE)),
            ("codificacao", criar_codificador(REMOVER)),
            ("modelo", floresta()),
        ]),
    }


def comparar_estrategias(X_train, y_train):
    linhas = []
    for nome, pipeline in criar_estrategias().items():
        res = cross_validate(pipeline, X_train, y_train, cv=CV,
                             scoring=METRICAS, n_jobs=1)
        linha = {"estratégia": nome}
        for metrica in METRICAS:
            linha[metrica] = res[f"test_{metrica}"].mean()
        linha["desvio F1"] = res["test_F1 macro"].std()
        linhas.append(linha)
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    print("Distribuição das classes no treino:")
    for classe, n in y_train.value_counts().reindex(ORDEM_CLASSE).items():
        print(f"  {classe}: {n} ({100 * n / len(y_train):.1f}%)")

    print("\nComparação das estratégias (validação cruzada, 5 folds):")
    resultado = comparar_estrategias(X_train, y_train)
    print(resultado.to_string(index=False, float_format="%.4f"))

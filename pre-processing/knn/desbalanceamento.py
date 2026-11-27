from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from comum import (BINARIOS_KNN, CV, NOMINAIS, NUMERICOS, RANDOM_STATE,
                   carregar_treino_teste)
from remocao_redundancia import DERIVADOS, REMOVER_NACIONALIDADE, Derivados
from selecao_atributos import criar_seletor
from tipagens import ORDEM_CLASSE
from transformacao import INDICADORES_SEM_APROVACAO, Transformacao

K_ATRIBUTOS = 20  # melhor resultado de selecao_atributos.py (teste F)

NUM = [c for c in NUMERICOS + DERIVADOS if c not in REMOVER_NACIONALIDADE]
BIN = BINARIOS_KNN + INDICADORES_SEM_APROVACAO
NOM = [c for c in NOMINAIS if c not in REMOVER_NACIONALIDADE]

METRICAS = {"F1 macro": "f1_macro"}
for _classe in ORDEM_CLASSE:
    METRICAS[f"Recall {_classe}"] = make_scorer(
        recall_score, labels=[_classe], average="macro")


def criar_amostrador(estrategia):
    if estrategia == "subamostragem":
        return RandomUnderSampler(random_state=RANDOM_STATE)
    if estrategia == "sobreamostragem":
        return RandomOverSampler(random_state=RANDOM_STATE)
    if estrategia == "smotenc":
        # binários e nominais são categóricos: o SMOTENC copia o valor mais
        # comum entre os vizinhos em vez de interpolar (não gera 0,4)
        return SMOTENC(categorical_features=BIN + NOM,
                       random_state=RANDOM_STATE)
    return "passthrough"


def criar_pipeline(estrategia=None, pesos="uniform", n_vizinhos=5,
                   k_atributos=K_ATRIBUTOS, metrica="euclidean"):
    # A amostragem fica entre a padronização e o one-hot: assim o SMOTENC
    # vê cada nominal como uma coluna só. Tudo roda só no treino de cada fold;
    # o teste nunca é reamostrado.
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
        ("selecao", criar_seletor(k_atributos, "f_anova")),
        ("knn", KNeighborsClassifier(n_neighbors=n_vizinhos, weights=pesos,
                                     metric=metrica)),
    ])


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    print("Distribuição das classes no treino:")
    for classe, n in y_train.value_counts().reindex(ORDEM_CLASSE).items():
        print(f"  {classe}: {n} ({100 * n / len(y_train):.1f}%)")
    n_min = y_train.value_counts().min()
    n_max = y_train.value_counts().max()
    print(f"\nPor fold de treino (4/5 do treino), cada classe fica com cerca de:")
    print(f"  subamostragem: {int(n_min * 0.8)} alunos")
    print(f"  sobreamostragem e SMOTENC: {int(n_max * 0.8)} alunos")

    variantes = [
        ("Sem tratamento (weights='uniform')", None, "uniform"),
        ("weights='distance'", None, "distance"),
        ("Subamostragem + distance", "subamostragem", "distance"),
        ("Sobreamostragem + distance", "sobreamostragem", "distance"),
        ("SMOTENC + distance", "smotenc", "distance"),
    ]
    print(f"\nKNN (k=5, top {K_ATRIBUTOS} atributos), validação cruzada "
          f"de 5 folds:")
    for rotulo, estrategia, pesos in variantes:
        res = cross_validate(criar_pipeline(estrategia, pesos),
                             X_train, y_train, cv=CV, scoring=METRICAS)
        print(f"  {rotulo}:")
        for metrica in METRICAS:
            notas = res[f"test_{metrica}"]
            print(f"    {metrica}: {notas.mean():.4f} "
                  f"(desvio {notas.std():.4f})")

import sys
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

sys.path.append(str(Path(__file__).resolve().parent.parent / "geral"))

from divisao_treino_teste import (CV, RANDOM_STATE, SCORING,
                                  carregar_treino_teste)

from codificacao import criar_codificador

DUPLICATAS_EXATAS = ["Nacionality", "Daytime/evening attendance"]

ARQUIVO_RESULTADO = Path(__file__).resolve().parent / "melhores_hiperparametros.json"

GRADE = {
    "modelo__n_estimators": [200, 300, 500],
    "modelo__max_depth": [8, 12, 20, None],
    "modelo__min_samples_leaf": [1, 2, 5, 10],
    "modelo__max_features": ["sqrt", "log2"],
}


def criar_pipeline(**hiperparametros):
    return Pipeline([
        ("codificacao", criar_codificador(DUPLICATAS_EXATAS)),
        ("modelo", RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
            **hiperparametros,
        )),
    ])


def buscar(X_train, y_train):
    busca = GridSearchCV(
        criar_pipeline(),
        GRADE,
        cv=CV,
        scoring=SCORING,
        n_jobs=-1,
    )
    busca.fit(X_train, y_train)
    return busca


def tabela_resultados(busca, n=5):
    res = pd.DataFrame(busca.cv_results_)
    colunas = {f"param_{p}": p.replace("modelo__", "") for p in GRADE}
    tabela = res[list(colunas) + ["mean_test_score", "std_test_score"]]
    tabela = tabela.rename(columns={**colunas,
                                    "mean_test_score": "F1 macro",
                                    "std_test_score": "desvio"})
    return tabela.sort_values("F1 macro", ascending=False).head(n)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    n_combinacoes = 1
    for valores in GRADE.values():
        n_combinacoes *= len(valores)
    print(f"Testando {n_combinacoes} combinações x 5 folds "
          f"= {n_combinacoes * 5} treinos...")

    busca = buscar(X_train, y_train)
    melhores = {p.replace("modelo__", ""): v
                for p, v in busca.best_params_.items()}

    print("\nMelhores hiperparâmetros:")
    for nome, valor in melhores.items():
        print(f"  {nome}: {valor}")
    print(f"F1 macro (validação cruzada): {busca.best_score_:.4f}")

    print("\n5 melhores combinações:")
    print(tabela_resultados(busca).to_string(index=False,
                                             float_format="%.4f"))

    ARQUIVO_RESULTADO.write_text(json.dumps(
        {"hiperparametros": melhores, "f1_macro_cv": float(busca.best_score_)},
        indent=2, ensure_ascii=False))
    print(f"\nResultado salvo em {ARQUIVO_RESULTADO.name}")

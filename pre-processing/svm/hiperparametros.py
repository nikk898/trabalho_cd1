#tem um erro em hiperparametros
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV

from comum import CV, carregar_treino_teste
from desbalanceamento import METRICAS, criar_pipeline

ARQUIVO_RESULTADO = Path(__file__).resolve().parent / "melhores_hiperparametros.json"

GRADE = [
    {
        "svm__kernel": ["linear"],
        "svm__C": [0.1, 1.0, 10.0, 100.0],
        "svm__class_weight": ["balanced", None],
        "selecao__k": [30, 45, "all"],
    },
    {
        "svm__kernel": ["rbf"],
        "svm__C": [0.1, 1.0, 10.0, 100.0],
        "svm__gamma": ["scale", 0.001, 0.01, 0.1],
        "svm__class_weight": ["balanced", None],
        "selecao__k": [30, 45, "all"],
    },
]


def tabela_resultados(busca, n=10):
    res = pd.DataFrame(busca.cv_results_)
    tabela = pd.DataFrame({
        "kernel": res["param_svm__kernel"],
        "C": res["param_svm__C"],
        "gamma": res["param_svm__gamma"].fillna("-"),
        "class_weight": res["param_svm__class_weight"].fillna("None"),
        "atributos": res["param_selecao__k"],
        "F1 macro": res["mean_test_F1 macro"],
        "desvio": res["std_test_F1 macro"],
        "Recall Enrolled": res["mean_test_Recall Enrolled"],
    })
    return tabela.sort_values("F1 macro", ascending=False).head(n)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    n_combinacoes = sum(
        len(g["svm__C"]) * len(g.get("svm__gamma", [1])) *
        len(g["svm__class_weight"]) * len(g["selecao__k"])
        for g in GRADE
    )
    print(f"Testando {n_combinacoes} combinações x 5 folds "
          f"= {n_combinacoes * 5} treinos...")

    busca = GridSearchCV(criar_pipeline(), GRADE, cv=CV, scoring=METRICAS,
                         refit="F1 macro", n_jobs=-1)
    busca.fit(X_train, y_train)

    p = busca.best_params_
    melhores = {
        "kernel": p["svm__kernel"],
        "C": p["svm__C"],
        "gamma": p.get("svm__gamma", "scale"),
        "class_weight": p["svm__class_weight"],
        "k_atributos": p["selecao__k"],
    }
    i = busca.best_index_
    res = busca.cv_results_

    print("\nMelhores hiperparâmetros:")
    for nome, valor in melhores.items():
        print(f"  {nome}: {valor}")
    print("Validação cruzada (5 folds):")
    for metrica in METRICAS:
        print(f"  {metrica}: {res[f'mean_test_{metrica}'][i]:.4f} "
              f"(desvio {res[f'std_test_{metrica}'][i]:.4f})")

    print("\n10 melhores combinações:")
    print(tabela_resultados(busca).to_string(index=False,
                                             float_format=lambda x: f"{x:.4f}"))

    ARQUIVO_RESULTADO.write_text(json.dumps(melhores, indent=2,
                                            ensure_ascii=False))
    print(f"\nSalvo em {ARQUIVO_RESULTADO.name}")


#tem um erro em hiperparametros
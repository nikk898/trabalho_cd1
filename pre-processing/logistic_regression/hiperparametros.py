import json
import sys
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, ParameterGrid

sys.path.append(str(Path(__file__).resolve().parent.parent / "geral"))

from divisao_treino_teste import CV, SCORING, carregar_treino_teste

from balanceamento import criar_pipeline

ARQUIVO_RESULTADO = Path(__file__).resolve().parent / "melhores_hiperparametros.json"
C_VALORES = [0.001, 0.01, 0.1, 1, 10, 100]


def _versao(): return tuple(int(x) for x in sklearn.__version__.split(".")[:2])


def criar_grade():
    if _versao() >= (1, 8):
        reg = [{"modelo__solver": ["lbfgs"], "modelo__l1_ratio": [0]},
               {"modelo__solver": ["saga"], "modelo__l1_ratio": [0.5, 1]}]
    else:
        reg = [{"modelo__solver": ["lbfgs"], "modelo__penalty": ["l2"]},
               {"modelo__solver": ["saga"], "modelo__penalty": ["elasticnet"],
                "modelo__l1_ratio": [0.5, 1.0]}]
    return [{**r, "modelo__C": C_VALORES} for r in reg]


def descrever(params):
    l1 = params.get("modelo__l1_ratio", 0)
    reg = "L2" if (l1 == 0 or params.get("modelo__penalty") == "l2") else \
          ("L1" if l1 == 1 else f"elastic net ({l1})")
    return reg


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    busca = GridSearchCV(criar_pipeline("balanced"), criar_grade(), cv=CV,
                         scoring=SCORING, n_jobs=-1)
    n_comb = len(ParameterGrid(criar_grade()))
    print(f"Testando {n_comb} combinações x {CV.get_n_splits()} folds = "
          f"{n_comb * CV.get_n_splits()} treinos...")
    busca.fit(X_train, y_train)

    melhor = busca.best_params_
    print("\nMelhores hiperparâmetros:")
    print(f"  C: {melhor['modelo__C']}")
    print(f"  regularização: {descrever(melhor)}")
    print(f"  solver: {melhor['modelo__solver']}")
    print(f"F1 macro (validação cruzada): {busca.best_score_:.4f}")

    r = pd.DataFrame(busca.cv_results_)
    r["regularização"] = [descrever(p) for p in r["params"]]
    r["C"] = r["param_modelo__C"]
    top = (r.sort_values("mean_test_score", ascending=False).head(5)
            [["C", "regularização", "mean_test_score", "std_test_score"]]
            .rename(columns={"mean_test_score": "F1 macro", "std_test_score": "desvio"}))
    print("\n5 melhores combinações:")
    print(top.round(4).to_string(index=False))

    hp = {k.replace("modelo__", ""): v for k, v in melhor.items()}
    ARQUIVO_RESULTADO.write_text(json.dumps(
        {"hiperparametros": hp, "f1_macro_cv": float(busca.best_score_)},
        indent=2, ensure_ascii=False, default=lambda o: o.item()))
    print(f"\nResultado salvo em {ARQUIVO_RESULTADO.name}")

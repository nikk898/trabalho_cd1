import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV

from comum import CV, carregar_treino_teste
from desbalanceamento import METRICAS, criar_amostrador, criar_pipeline

ARQUIVO_RESULTADO = Path(__file__).resolve().parent / "melhores_hiperparametros.json"

AMOSTRAGENS = {"nenhuma": None, "subamostragem": "subamostragem",
               "smotenc": "smotenc"}

COMUM = {
    "knn__n_neighbors": [11, 15, 21, 25, 31],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
    "selecao__k": [15, 20, 30],
    "amostragem": [criar_amostrador(e) for e in AMOSTRAGENS.values()],
}
TRANSFORMACOES = ("transformacao__log", "transformacao__winsorizar",
                  "transformacao__sem_aprovacao")
GRADE = [
    {**COMUM, **{p: [True] for p in TRANSFORMACOES}},   # com transformações
    {**COMUM, **{p: [False] for p in TRANSFORMACOES}},  # sem transformações
]


def nome_amostragem(valor):
    if isinstance(valor, str):
        return "nenhuma"
    return {"RandomUnderSampler": "subamostragem",
            "SMOTENC": "smotenc"}[type(valor).__name__]


def tabela_resultados(busca, n=10):
    res = pd.DataFrame(busca.cv_results_)
    tabela = pd.DataFrame({
        "vizinhos": res["param_knn__n_neighbors"],
        "pesos": res["param_knn__weights"],
        "métrica": res["param_knn__metric"],
        "atributos": res["param_selecao__k"],
        "amostragem": res["param_amostragem"].map(nome_amostragem),
        "transf.": res["param_transformacao__log"].map({True: "sim",
                                                        False: "não"}),
        "F1 macro": res["mean_test_F1 macro"],
        "desvio": res["std_test_F1 macro"],
        "Recall Enrolled": res["mean_test_Recall Enrolled"],
    })
    return tabela.sort_values("F1 macro", ascending=False).head(n)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    n_combinacoes = 0
    for grade in GRADE:
        n = 1
        for valores in grade.values():
            n *= len(valores)
        n_combinacoes += n
    print(f"Testando {n_combinacoes} combinações x 5 folds "
          f"= {n_combinacoes * 5} treinos...")

    busca = GridSearchCV(criar_pipeline(), GRADE, cv=CV, scoring=METRICAS,
                         refit="F1 macro", n_jobs=-1)
    busca.fit(X_train, y_train)

    p = busca.best_params_
    melhores = {
        "n_vizinhos": p["knn__n_neighbors"],
        "pesos": p["knn__weights"],
        "metrica": p["knn__metric"],
        "k_atributos": p["selecao__k"],
        "amostragem": nome_amostragem(p["amostragem"]),
        "transformacoes": p["transformacao__log"],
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
                                             float_format="%.4f"))

    tabela = tabela_resultados(busca, n=None)
    print("\nMelhor F1 macro por tipo de amostragem:")
    for amostragem, grupo in tabela.groupby("amostragem", sort=False):
        melhor = grupo.iloc[0]
        print(f"  {amostragem}: F1 macro = {melhor['F1 macro']:.4f}, "
              f"Recall Enrolled = {melhor['Recall Enrolled']:.4f} "
              f"(vizinhos={melhor['vizinhos']}, pesos={melhor['pesos']}, "
              f"métrica={melhor['métrica']}, atributos={melhor['atributos']})")

    ARQUIVO_RESULTADO.write_text(json.dumps(melhores, indent=2,
                                            ensure_ascii=False))
    print(f"\nSalvo em {ARQUIVO_RESULTADO.name}")

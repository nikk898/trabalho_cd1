import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from agregacao import agrupar_categorias
from tipagens import CLASSE, definir_tipos, load_data
from valores_impossiveis import remover_impossiveis

RANDOM_STATE = 42
TAMANHO_TESTE = 0.20
SCORING = "f1_macro"

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def carregar_base():
    df = load_data()
    df = df.drop_duplicates().reset_index(drop=True)
    df, _ = remover_impossiveis(df)
    df = definir_tipos(df)
    df = agrupar_categorias(df)
    return df


def carregar_treino_teste():
    df = carregar_base()
    X = df.drop(columns=CLASSE)
    y = df[CLASSE]
    return train_test_split(
        X, y,
        test_size=TAMANHO_TESTE,
        stratify=y,
        random_state=RANDOM_STATE,
    )


def proporcoes(y_total, y_train, y_test):
    linhas = {}
    for nome, y in (("Base", y_total), ("Treino", y_train), ("Teste", y_test)):
        contagem = y.value_counts().reindex(y_total.cat.categories)
        linhas[nome] = [f"{n} ({100 * n / len(y):.1f}%)" for n in contagem]
    return pd.DataFrame(linhas, index=y_total.cat.categories)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()
    y_total = pd.concat([y_train, y_test])

    print(f"Treino: {len(X_train)} registros")
    print(f"Teste: {len(X_test)} registros")
    print(f"Atributos: {X_train.shape[1]}")
    print("\nDistribuição das classes:")
    print(proporcoes(y_total, y_train, y_test).to_string())

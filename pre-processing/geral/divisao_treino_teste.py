"""
Divisão treino/teste da base
"Predict Students' Dropout and Academic Success" (UCI, id 697).

Ponto de entrada único dos dados para os quatro algoritmos: aplica a etapa
geral (duplicatas, valores impossíveis, tipos e agrupamento) e divide a base
em 80% treino e 20% teste, estratificado pela classe e com semente fixa.
Todos devem importar carregar_treino_teste() em vez de dividir por conta
própria, para que os modelos sejam avaliados no mesmo conjunto de teste.

Depende de valores_impossiveis.py, tipos_atributos.py e
agrupamento_categorias.py (mesma pasta).
"""
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from agregacao import agrupar_categorias
from tipagens import CLASSE, definir_tipos, load_data
from valores_impossiveis import remover_impossiveis

# ---------------------------------------------------------------------------
# Convenções compartilhadas pelo grupo
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TAMANHO_TESTE = 0.20
SCORING = "f1_macro"

# Validação cruzada para escolher hiperparâmetros, sempre dentro do treino.
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------------
# Base pronta e divisão
# ---------------------------------------------------------------------------
def carregar_base():
    """Base inteira depois da etapa geral e do agrupamento.
    Nenhum desses passos aprende parâmetros dos dados, então podem vir
    antes da divisão sem vazamento."""
    df = load_data()
    df = df.drop_duplicates().reset_index(drop=True)
    df, _ = remover_impossiveis(df)
    df = definir_tipos(df)
    df = agrupar_categorias(df)
    return df


def carregar_treino_teste():
    """Retorna X_train, X_test, y_train, y_test (80/20, estratificado)."""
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
    """Tabela com registros e proporção de cada classe nos três conjuntos."""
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

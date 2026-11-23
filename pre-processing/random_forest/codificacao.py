import sys
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

sys.path.append(str(Path(__file__).resolve().parent.parent / "geral"))

from agrupamento_categorias import NOMINAIS_AGRUPADOS
from divisao_treino_teste import carregar_treino_teste


def criar_codificador(remover=()):
    """ColumnTransformer: one-hot nos nominais, o resto passa direto.
    remover: atributos a descartar (usado na etapa de redundância)."""
    remover = list(remover)
    nominais = [c for c in NOMINAIS_AGRUPADOS if c not in remover]
    one_hot = OneHotEncoder(
        handle_unknown="ignore",  # categoria que não apareceu no treino vira tudo 0
        sparse_output=False,      # matriz comum, para manter nomes de colunas
        # Sem drop="first": remover uma categoria só importa em modelos lineares.
    )
    transformadores = [("one_hot", one_hot, nominais)]
    if remover:
        transformadores.append(("remover", "drop", remover))
    codificador = ColumnTransformer(
        transformers=transformadores,
        remainder="passthrough",
        verbose_feature_names_out=False,  # nomes como "Course_9119"
    )
    return codificador.set_output(transform="pandas")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = carregar_treino_teste()

    codificador = criar_codificador()
    X_train_cod = codificador.fit_transform(X_train)  # aprende só no treino
    X_test_cod = codificador.transform(X_test)        # apenas aplica no teste

    n_one_hot = sum(len(c) for c in
                    codificador.named_transformers_["one_hot"].categories_)
    n_direto = X_train.shape[1] - len(NOMINAIS_AGRUPADOS)

    print(f"Atributos antes: {X_train.shape[1]}")
    print(f"  Nominais codificados: {len(NOMINAIS_AGRUPADOS)} -> "
          f"{n_one_hot} colunas one-hot")
    print(f"  Mantidos como estão: {n_direto}")
    print(f"Atributos depois: {X_train_cod.shape[1]}")
    print(f"\nTreino: {X_train_cod.shape}")
    print(f"Teste: {X_test_cod.shape}")

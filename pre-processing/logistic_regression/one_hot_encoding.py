import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NOMINAIS = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's occupation", "Father's occupation",
]
QUALIFICACOES = ["Mother's qualification", "Father's qualification"]


def _como_numerico(serie):
    if isinstance(serie.dtype, pd.CategoricalDtype):
        if serie.cat.ordered:
            return serie.cat.codes.astype("float64")
        return pd.to_numeric(serie.astype(str), errors="raise").astype("float64")
    return pd.to_numeric(serie, errors="raise").astype("float64")


def _indicadores_desconhecido(X):
    return [c for c in X.columns
            if c.startswith(("Mother's qualification", "Father's qualification"))
            and c not in QUALIFICACOES
            and any(k in c.lower() for k in ("desconhec", "unknown"))]


def codificar_regressao_logistica(X_treino, X_teste=None, nominais=None,
                                  qualificacoes=None, verbose=True):
    nominais = nominais or [c for c in NOMINAIS if c in X_treino.columns]
    qualificacoes = qualificacoes or [c for c in QUALIFICACOES if c in X_treino.columns]
    faltando = [c for c in NOMINAIS + QUALIFICACOES
                if c not in X_treino.columns and c in (nominais + qualificacoes)]
    if faltando:
        raise KeyError(f"Colunas não encontradas: {faltando}")

    tr = X_treino.copy()
    te = None if X_teste is None else X_teste.copy()

    referencias = {c: tr[c].astype(str).value_counts().idxmax() for c in nominais}
    categorias = {c: sorted(tr[c].astype(str).unique()) for c in nominais}
    drop = [referencias[c] for c in nominais]

    enc = OneHotEncoder(
        categories=[categorias[c] for c in nominais],
        drop=drop,
        handle_unknown="ignore",
        sparse_output=False,
    ).set_output(transform="pandas")
    dummies_tr = enc.fit_transform(tr[nominais].astype(str))
    dummies_tr.index = tr.index

    tr = pd.concat([tr.drop(columns=nominais), dummies_tr], axis=1)
    if te is not None:
        dummies_te = enc.transform(te[nominais].astype(str))
        dummies_te.index = te.index
        te = pd.concat([te.drop(columns=nominais), dummies_te], axis=1)

    scaler = StandardScaler()
    for c in qualificacoes:
        tr[c] = _como_numerico(tr[c])
        if te is not None:
            te[c] = _como_numerico(te[c])
    if qualificacoes:
        tr[qualificacoes] = scaler.fit_transform(tr[qualificacoes])
        if te is not None:
            te[qualificacoes] = scaler.transform(te[qualificacoes])

    if verbose:
        print("Codificação para Regressão Logística:")
        print("\n  Nominais -> one-hot com categoria de referência removida:")
        for c in nominais:
            n_cat = len(categorias[c])
            freq = (X_treino[c].astype(str) == referencias[c]).mean()
            print(f"    {c}: {n_cat} categorias -> {n_cat - 1} dummies "
                  f"(referência = '{referencias[c]}', {freq:.1%} do treino)")
        total = dummies_tr.shape[1]
        print(f"    Colunas geradas pelo one-hot: {total} "
              f"(sem referência: {total + len(nominais)} -> {total})")
        print("\n  Qualificações dos pais -> ordinais + z-score (ajuste no treino):")
        for c, m, s in zip(qualificacoes, scaler.mean_, scaler.scale_):
            print(f"    {c}: média={m:.3f}, desvio={s:.3f} -> "
                  f"treino média={tr[c].mean():.3f}, desvio={tr[c].std(ddof=0):.3f}")
        ind = _indicadores_desconhecido(tr)
        if ind:
            print(f"    Indicadores de desconhecido mantidos em 0/1: {ind}")
        print(f"\n  Atributos antes: {X_treino.shape[1]} -> depois: {tr.shape[1]}")
        print(f"  Treino: {tr.shape}")
        if te is not None:
            print(f"  Teste:  {te.shape}")

    return tr, te, {"onehot": enc, "scaler_qualificacoes": scaler,
                    "referencias": referencias}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geral"))
    from divisao_treino_teste import carregar_treino_teste

    from z_score import padronizar_zscore

    X_treino, _, y_treino, _ = carregar_treino_teste()

    X_treino_cod, _, obj = codificar_regressao_logistica(X_treino)
    X_treino_z, _, _ = padronizar_zscore(X_treino_cod)

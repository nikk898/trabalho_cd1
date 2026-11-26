import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

CONTAGENS = [
    f"Curricular units {sem} sem ({tipo})"
    for sem in ("1st", "2nd")
    for tipo in ("credited", "enrolled", "evaluations", "approved",
                 "without evaluations")
]
NOTAS_SEMESTRAIS = [f"Curricular units {sem} sem (grade)" for sem in ("1st", "2nd")]

NUMERICAS_BASE = (
    ["Application order", "Age at enrollment",
     "Previous qualification (grade)", "Admission grade",
     "Unemployment rate", "Inflation rate", "GDP"]
    + CONTAGENS + NOTAS_SEMESTRAIS
)


def colunas_para_padronizar(X):
    cols = [c for c in NUMERICAS_BASE if c in X.columns]
    for c in X.columns:
        if (c.startswith(("Mother's qualification", "Father's qualification"))
                and pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > 2):
            cols.append(c)
    return list(dict.fromkeys(cols))


def padronizar_zscore(X_treino, X_teste=None, colunas=None, log1p_contagens=False,
                      verbose=True):
    colunas = colunas or colunas_para_padronizar(X_treino)
    ausentes = [c for c in colunas if c not in X_treino.columns]
    if ausentes:
        raise KeyError(f"Colunas não encontradas: {ausentes}")

    tr, te = X_treino.copy(), (None if X_teste is None else X_teste.copy())

    if log1p_contagens:
        for c in [c for c in CONTAGENS if c in colunas]:
            tr[c] = np.log1p(tr[c])
            if te is not None:
                te[c] = np.log1p(te[c])

    tr[colunas] = tr[colunas].astype("float64")
    scaler = StandardScaler()
    antes = tr[colunas].agg(["mean", "std"]).T
    tr[colunas] = scaler.fit_transform(tr[colunas])
    if te is not None:
        te[colunas] = te[colunas].astype("float64")
        te[colunas] = scaler.transform(te[colunas])

    if verbose:
        print("Padronização z-score (média e desvio calculados só no treino):")
        print(f"  Atributos padronizados: {len(colunas)}")
        print(f"  Mantidos como estão (binários/one-hot): {tr.shape[1] - len(colunas)}")
        print(f"\n  Estatísticas do treino ANTES (média, desvio):")
        print(antes.round(3).rename(columns={"mean": "média", "std": "desvio"})
              .to_string(header=True).replace("\n", "\n  "))
        print(f"\n  Treino DEPOIS: média máx |x| = {tr[colunas].mean().abs().max():.3f}, "
              f"desvio = {tr[colunas].std().min():.3f} a {tr[colunas].std().max():.3f}")
        if te is not None:
            print(f"  Teste  DEPOIS: média = {te[colunas].mean().min():.3f} a "
                  f"{te[colunas].mean().max():.3f}, desvio = "
                  f"{te[colunas].std().min():.3f} a {te[colunas].std().max():.3f} "
                  "(não precisa ser 0/1: usa média/desvio do treino)")
        print(f"\n  Treino: {tr.shape}")
        if te is not None:
            print(f"  Teste:  {te.shape}")
    return tr, te, scaler


def montar_padronizador(X_treino, colunas=None):
    colunas = colunas or colunas_para_padronizar(X_treino)
    return ColumnTransformer(
        [("z", StandardScaler(), colunas)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geral"))
    from divisao_treino_teste import carregar_treino_teste

    X_treino, _, y_treino, _ = carregar_treino_teste()

    X_treino_z, _, scaler = padronizar_zscore(X_treino)
    print(X_treino_z[colunas_para_padronizar(X_treino)].agg(["mean", "std"]).round(3))

from pathlib import Path

import pandas as pd

INF = float("inf")
BINARIO = {0, 1}

QUALIFICACOES = {
    1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 18, 19, 20, 22, 25, 26, 27, 29,
    30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
}
OCUPACOES = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99,
    101, 102, 103, 112, 114, 121, 122, 123, 124, 125,
    131, 132, 134, 135, 141, 143, 144, 151, 152, 153, 154, 161, 163,
    171, 172, 173, 174, 175, 181, 182, 183, 191, 192, 193, 194, 195,
}

DOMINIOS = {
    "Marital status": {1, 2, 3, 4, 5, 6},
    "Application mode": {1, 2, 5, 7, 10, 15, 16, 17, 18, 26, 27, 39, 42, 43,
                         44, 51, 53, 57},
    "Course": {33, 171, 8014, 9003, 9070, 9085, 9119, 9130, 9147, 9238, 9254,
               9500, 9556, 9670, 9773, 9853, 9991},
    "Previous qualification": {1, 2, 3, 4, 5, 6, 9, 10, 12, 14, 15, 19, 38,
                               39, 40, 42, 43},
    # "Nacionality" (sic) é a grafia usada no cabeçalho do data.csv.
    "Nacionality": {1, 2, 6, 11, 13, 14, 17, 21, 22, 24, 25, 26, 32, 41, 62,
                    100, 101, 103, 105, 108, 109},
    "Mother's qualification": QUALIFICACOES,
    "Father's qualification": QUALIFICACOES,
    "Mother's occupation": OCUPACOES,
    "Father's occupation": OCUPACOES,
    "Target": {"Dropout", "Enrolled", "Graduate"},
}

COLUNAS_BINARIAS = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]
for _col in COLUNAS_BINARIAS:
    DOMINIOS[_col] = BINARIO


FAIXAS = {
    "Application order": (0, 9),
    "Previous qualification (grade)": (0, 200),
    "Admission grade": (0, 200),
    "Age at enrollment": (16, 100),
    "Unemployment rate": (0, 100),
    "Inflation rate": (-100, INF),
    "GDP": (-100, INF),
}

CONTAGENS = []
for _sem in ("1st", "2nd"):
    for _tipo in ("credited", "enrolled", "evaluations", "approved",
                  "without evaluations"):
        _col = f"Curricular units {_sem} sem ({_tipo})"
        CONTAGENS.append(_col)
        FAIXAS[_col] = (0, INF)
    FAIXAS[f"Curricular units {_sem} sem (grade)"] = (0, 20)

INTEIROS = CONTAGENS + ["Application order", "Age at enrollment"]

def load_data():
    base = Path(__file__).resolve().parents[2]
    df = pd.read_csv(base / "dataset" / "data.csv", sep=";",
                     encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    return df


def checar_colunas(df):
    """Falha se alguma coluna esperada não existir (evita checagem silenciosa)."""
    esperadas = set(DOMINIOS) | set(FAIXAS)
    faltando = sorted(esperadas - set(df.columns))
    if faltando:
        raise KeyError(f"Colunas não encontradas no CSV: {faltando}")


def mascara_impossiveis(df):
    """Retorna um DataFrame booleano (linhas x atributos checados):
    True onde o valor é impossível. NaN reais ficam como False."""
    checar_colunas(df)
    mascara = pd.DataFrame(False, index=df.index,
                           columns=list(dict.fromkeys([*DOMINIOS, *FAIXAS])))


    for col, dominio in DOMINIOS.items():
        s = df[col]
        if col == "Target":
            s = s.astype("string").str.strip()
        mascara[col] = s.notna() & ~s.isin(dominio)


    for col, (minimo, maximo) in FAIXAS.items():
        original = df[col]
        num = pd.to_numeric(original, errors="coerce")

        nao_numerico = original.notna() & num.isna()
        fora_faixa = num.notna() & ((num < minimo) | (num > maximo))
        impossivel = nao_numerico | fora_faixa
        if col in INTEIROS:
            impossivel |= num.notna() & (num < INF) & (num % 1 != 0)
        mascara[col] = impossivel

    return mascara


def resumo_impossiveis(df, mascara):
    """Tabela com quantidade, percentual e exemplos por atributo."""
    linhas = []
    for col in mascara.columns:
        n = int(mascara[col].sum())
        if n:
            exemplos = df.loc[mascara[col], col].unique()[:5].tolist()
            linhas.append({"atributo": col, "registros": n,
                           "pct": round(100 * n / len(df), 2),
                           "exemplos": exemplos})
    return pd.DataFrame(linhas, columns=["atributo", "registros", "pct",
                                         "exemplos"])


def checar_coerencia(df):
    regras = {}
    for sem in ("1st", "2nd"):
        p = f"Curricular units {sem} sem"
        regras[f"{sem}: approved > enrolled"] = (
            df[f"{p} (approved)"] > df[f"{p} (enrolled)"])
        regras[f"{sem}: grade > 0 sem unidades matriculadas"] = (
            (df[f"{p} (grade)"] > 0) & (df[f"{p} (enrolled)"] == 0))
        regras[f"{sem}: approved > 0 e grade = 0"] = (
            (df[f"{p} (approved)"] > 0) & (df[f"{p} (grade)"] == 0))
    return {regra: int(m.sum()) for regra, m in regras.items()}

def remover_impossiveis(df):
    """Remove as linhas com pelo menos um valor impossível.
    Retorna (df_limpo, resumo)."""
    mascara = mascara_impossiveis(df)
    resumo = resumo_impossiveis(df, mascara)
    linhas_ruins = mascara.any(axis=1)
    return df.loc[~linhas_ruins].reset_index(drop=True), resumo


if __name__ == "__main__":
    df = load_data()
    n_antes = len(df)

    df_limpo, resumo = remover_impossiveis(df)

    if resumo.empty:
        print("Nenhum valor impossível encontrado.")
    else:
        print("Valores impossíveis por atributo:")
        print(resumo.to_string(index=False))

    print(f"\nRegistros antes: {n_antes}")
    print(f"Registros removidos: {n_antes - len(df_limpo)}")
    print(f"Registros depois: {len(df_limpo)}")

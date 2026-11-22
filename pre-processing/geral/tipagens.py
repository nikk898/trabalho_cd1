"""
No data.csv todos os atributos categóricos vêm codificados como inteiros
(ex.: Course = 9119), mas esses números são só rótulos, sem ordem nem
magnitude. Este passo declara o tipo correto de cada atributo para que
nenhuma etapa posterior trate um código como quantidade.
"""
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# 1. Classificação dos atributos
# ---------------------------------------------------------------------------
# Nominais: códigos sem ordem. As qualificações dos pais ficam como nominais
# por enquanto: os códigos originais não seguem a ordem de escolaridade
# (o 34, "desconhecido", fica no meio). Elas só viram ordinais depois do
# agrupamento da seção 2, quando forem recodificadas para 0, 1, 2...
NOMINAIS = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]

# Ordinais: a ordem tem significado (0 = primeira opção ... 9 = última),
# então o atributo continua numérico.
ORDINAIS = ["Application order"]

# Binários: 0/1, já prontos para qualquer algoritmo.
BINARIOS = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]

# Numéricos discretos (contagens e idade) e contínuos (notas e macroeconomia).
NUMERICOS_DISCRETOS = ["Age at enrollment"]
NUMERICOS_CONTINUOS = [
    "Previous qualification (grade)", "Admission grade",
    "Unemployment rate", "Inflation rate", "GDP",
]
for _sem in ("1st", "2nd"):
    for _tipo in ("credited", "enrolled", "evaluations", "approved",
                  "without evaluations"):
        NUMERICOS_DISCRETOS.append(f"Curricular units {_sem} sem ({_tipo})")
    NUMERICOS_CONTINUOS.append(f"Curricular units {_sem} sem (grade)")

CLASSE = "Target"
ORDEM_CLASSE = ["Dropout", "Enrolled", "Graduate"]


# ---------------------------------------------------------------------------
# 2. Carga dos dados
# ---------------------------------------------------------------------------
def load_data():
    # Ajuste o número de .parent conforme a pasta onde está o script.
    base = Path(__file__).resolve().parents[2]
    df = pd.read_csv(base / "dataset" / "data.csv", sep=";",
                     encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    return df


def checar_classificacao(df):
    """Garante que todo atributo foi classificado exatamente uma vez."""
    grupos = (NOMINAIS + ORDINAIS + BINARIOS + NUMERICOS_DISCRETOS
              + NUMERICOS_CONTINUOS + [CLASSE])
    repetidos = sorted({c for c in grupos if grupos.count(c) > 1})
    faltando = sorted(set(df.columns) - set(grupos))
    inexistentes = sorted(set(grupos) - set(df.columns))
    if repetidos or faltando or inexistentes:
        raise ValueError(
            f"Classificação inconsistente. Repetidos: {repetidos}; "
            f"sem tipo: {faltando}; inexistentes no CSV: {inexistentes}")


# ---------------------------------------------------------------------------
# 3. Conversão
# ---------------------------------------------------------------------------
def definir_tipos(df):
    """Retorna uma cópia do DataFrame com os tipos corretos."""
    checar_classificacao(df)
    df = df.copy()

    for col in NOMINAIS:
        df[col] = df[col].astype("category")

    for col in ORDINAIS + BINARIOS + NUMERICOS_DISCRETOS:
        df[col] = df[col].astype("int64")

    for col in NUMERICOS_CONTINUOS:
        df[col] = df[col].astype("float64")

    df[CLASSE] = pd.Categorical(df[CLASSE], categories=ORDEM_CLASSE)
    return df


if __name__ == "__main__":
    df = load_data()
    df_tipado = definir_tipos(df)

    grupos = {
        "Nominal (category)": NOMINAIS,
        "Ordinal (int64)": ORDINAIS,
        "Binário (int64)": BINARIOS,
        "Numérico discreto (int64)": NUMERICOS_DISCRETOS,
        "Numérico contínuo (float64)": NUMERICOS_CONTINUOS,
        "Classe (category)": [CLASSE],
    }
    print("Tipos de atributo:")
    for nome, colunas in grupos.items():
        print(f"  {nome}: {len(colunas)}")

    kb_antes = df.memory_usage(deep=True).sum() / 1024
    kb_depois = df_tipado.memory_usage(deep=True).sum() / 1024
    print(f"\nMemória: {kb_antes:.0f} KB -> {kb_depois:.0f} KB")

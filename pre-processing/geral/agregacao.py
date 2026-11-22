"""
Agregação de categorias na base
"Predict Students' Dropout and Academic Success" (UCI, id 697).

Vários atributos nominais têm muitos códigos, vários com poucos alunos.
Aqui eles são reunidos em grupos maiores por uma regra FIXA (dicionários
definidos a partir da documentação dos códigos). Como nada é calculado a
partir dos dados, o passo pode ser aplicado antes da divisão treino/teste
sem causar vazamento.

Depende de tipos_atributos.py (mesma pasta).
"""
import pandas as pd

from tipagens import definir_tipos, load_data


# ---------------------------------------------------------------------------
# 1. Funções auxiliares
# ---------------------------------------------------------------------------
def inverter(grupos):
    """{"Grupo": [códigos]} -> {código: "Grupo"}, recusando códigos repetidos."""
    mapa = {}
    for grupo, codigos in grupos.items():
        for codigo in codigos:
            if codigo in mapa:
                raise ValueError(f"Código {codigo} em dois grupos: "
                                 f"{mapa[codigo]} e {grupo}")
            mapa[codigo] = grupo
    return mapa


def aplicar_mapa(serie, mapa):
    """Troca cada código pelo seu grupo. Para com erro se algum código
    existente na base não estiver previsto no mapa."""
    codigos = serie.astype("int64")
    resultado = codigos.map(mapa)
    sem_grupo = sorted(codigos[resultado.isna()].unique())
    if sem_grupo:
        raise ValueError(f"{serie.name}: códigos sem grupo {sem_grupo}")
    return resultado


# ---------------------------------------------------------------------------
# 2. Regras de agrupamento
# ---------------------------------------------------------------------------
# Ocupações: códigos abaixo de 100 ficam como estão; os de três dígitos vão
# para o grande grupo indicado pelo dígito das dezenas (121 -> 2), com
# exceção de 101 a 103, que são as Forças Armadas (grupo 10).
NOMES_OCUPACAO = {
    0: "Estudante",
    1: "Dirigentes e gerentes",
    2: "Especialistas",
    3: "Técnicos de nível intermediário",
    4: "Administrativos",
    5: "Serviços, segurança e vendas",
    6: "Agricultura e pesca",
    7: "Indústria e construção",
    8: "Operadores de máquinas",
    9: "Não qualificados",
    10: "Forças Armadas",
    90: "Outra situação",
    99: "Em branco",
}


def grupo_ocupacao(codigo):
    if codigo < 100:
        return codigo
    if 101 <= codigo <= 103:
        return 10
    return (codigo // 10) % 10


OCUPACOES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99,
             101, 102, 103, 112, 114, 121, 122, 123, 124, 125,
             131, 132, 134, 135, 141, 143, 144, 151, 152, 153, 154, 161, 163,
             171, 172, 173, 174, 175, 181, 182, 183, 191, 192, 193, 194, 195]
MAPA_OCUPACAO = {c: NOMES_OCUPACAO[grupo_ocupacao(c)] for c in OCUPACOES}

# Qualificações dos pais: 4 níveis ordenados + "Desconhecido" (34).
# Códigos ambíguos (decisão do grupo):
#   18, 27, 31 -> Básico (cursos do antigo sistema, equivalentes ao 9º ano)
#   22, 33     -> Secundário/técnico (cursos técnicos de nível secundário)
MAPA_QUALIFICACAO = inverter({
    "Sem escolaridade": [35, 36],
    "Básico": [11, 18, 19, 26, 27, 29, 30, 31, 37, 38],
    "Secundário/técnico": [1, 9, 10, 12, 13, 14, 20, 22, 25, 33],
    "Superior": [2, 3, 4, 5, 6, 39, 40, 41, 42, 43, 44],
    "Desconhecido": [34],
})
NIVEIS_QUALIFICACAO = {
    "Sem escolaridade": 0,
    "Básico": 1,
    "Secundário/técnico": 2,
    "Superior": 3,
    # "Desconhecido" fica sem nível (NaN) e ganha um indicador próprio.
}

MAPA_APPLICATION_MODE = inverter({
    "Contingente geral": [1, 17, 18],
    "Contingentes especiais": [5, 16],
    "Portarias": [2, 10, 26, 27],
    "Maiores de 23 anos": [39],
    "Já diplomado": [7, 44, 53],
    "Mudança ou transferência": [42, 43, 51, 57],
    "Internacional": [15],
})

MAPA_NACIONALIDADE = {c: ("Portuguesa" if c == 1 else "Outra")
                      for c in [1, 2, 6, 11, 13, 14, 17, 21, 22, 24, 25, 26,
                                32, 41, 62, 100, 101, 103, 105, 108, 109]}

MAPA_PREVIOUS_QUALIFICATION = inverter({
    "Secundário": [1],
    "Básico ou secundário incompleto": [9, 10, 12, 14, 15, 19, 38],
    "Técnico": [39, 42],
    "Superior": [2, 3, 4, 5, 6, 40, 43],
})

# Estado civil: viúvo (4 alunos), separado (6) e divorciado (91) são raros
# e semelhantes entre si; casado e união estável também.
MAPA_ESTADO_CIVIL = inverter({
    "Solteiro": [1],
    "Casado ou união estável": [2, 5],
    "Divorciado, separado ou viúvo": [3, 4, 6],
})

AGRUPAMENTOS_NOMINAIS = {
    "Marital status": MAPA_ESTADO_CIVIL,
    "Application mode": MAPA_APPLICATION_MODE,
    "Previous qualification": MAPA_PREVIOUS_QUALIFICATION,
    "Nacionality": MAPA_NACIONALIDADE,
    "Mother's occupation": MAPA_OCUPACAO,
    "Father's occupation": MAPA_OCUPACAO,
}
QUALIFICACOES_PAIS = ["Mother's qualification", "Father's qualification"]

# Listas finais, para uso no ColumnTransformer de cada algoritmo.
NOMINAIS_AGRUPADOS = list(AGRUPAMENTOS_NOMINAIS) + ["Course"]
ORDINAIS_AGRUPADOS = QUALIFICACOES_PAIS          # 0 a 3, NaN = desconhecido
INDICADORES_DESCONHECIDO = [f"{c} unknown" for c in QUALIFICACOES_PAIS]


# ---------------------------------------------------------------------------
# 3. Aplicação
# ---------------------------------------------------------------------------
def agrupar_categorias(df):
    """Recebe o DataFrame já tipado (definir_tipos) e devolve uma cópia
    com as categorias agrupadas."""
    df = df.copy()

    for col, mapa in AGRUPAMENTOS_NOMINAIS.items():
        df[col] = aplicar_mapa(df[col], mapa).astype("category")

    # Course e Application order ficam como estão.

    for col in QUALIFICACOES_PAIS:
        grupo = aplicar_mapa(df[col], MAPA_QUALIFICACAO)
        df[f"{col} unknown"] = (grupo == "Desconhecido").astype("int64")
        # NaN onde é desconhecido: a imputação fica dentro do pipeline de
        # cada algoritmo, ajustada só no treino.
        df[col] = grupo.map(NIVEIS_QUALIFICACAO).astype("float64")

    return df


def colunas_one_hot(df, colunas):
    """Quantas colunas o one-hot geraria (uma por categoria)."""
    return sum(df[c].nunique() for c in colunas)


if __name__ == "__main__":
    df = definir_tipos(load_data())
    df_agrupado = agrupar_categorias(df)

    print("Categorias por atributo (antes -> depois):")
    for col in list(AGRUPAMENTOS_NOMINAIS) + QUALIFICACOES_PAIS:
        antes = df[col].nunique()
        if col in QUALIFICACOES_PAIS:
            depois = "4 níveis ordinais + indicador de desconhecido"
        else:
            depois = df_agrupado[col].nunique()
        print(f"  {col}: {antes} -> {depois}")

    nominais_antes = list(AGRUPAMENTOS_NOMINAIS) + QUALIFICACOES_PAIS + ["Course"]
    print(f"\nColunas geradas pelo one-hot: "
          f"{colunas_one_hot(df, nominais_antes)} -> "
          f"{colunas_one_hot(df_agrupado, NOMINAIS_AGRUPADOS)}")

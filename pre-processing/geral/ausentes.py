import pandas as pd
from pathlib import Path

def load_data():
    base = Path(__file__).resolve().parent.parent
    df_all = pd.read_csv(base / 'dataset' / 'data.csv', sep=';')
    return df_all

df = load_data()

nulos = df.isnull().sum()
print(nulos[nulos > 0])            # vazio se não houver nenhum
print("Total de NaN:", int(df.isnull().sum().sum()))

codigos = {
    "Mother's occupation":   [99, 90],
    "Father's occupation":   [99, 90],
    "Mother's qualification": [34],
    "Father's qualification": [34],
}

for coluna, valores in codigos.items():
    contagem = df[coluna].isin(valores).sum()
    pct = 100 * contagem / len(df)
    print(f"{coluna}: {contagem} registros ({pct:.1f}%) com os códigos {valores}")

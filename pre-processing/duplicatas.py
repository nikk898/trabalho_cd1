import pandas as pd
from pathlib import Path

def load_data():
    base = Path(__file__).resolve().parent.parent
    df_all = pd.read_csv(base / 'dataset' / 'data.csv', sep=';')
    return df_all

df = load_data()

n_duplicatas = int(df.duplicated().sum())
df = df.drop_duplicates()
print(f"Duplicatas removidas: {n_duplicatas}")

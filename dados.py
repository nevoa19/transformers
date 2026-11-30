import zipfile
import pandas as pd

ARQ_DADOS = "jena_climate_2009_2016.csv.zip"


def ler_jena():
    arq_zip = zipfile.ZipFile(ARQ_DADOS)
    nome = ""
    for n in arq_zip.namelist():
        if n.endswith(".csv"):
            nome = n
    df = pd.read_csv(arq_zip.open(nome))
    arq_zip.close()

    df["Date Time"] = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
    df = df.set_index("Date Time")
    return df


if __name__ == "__main__":
    df = ler_jena()
    print(f"linhas: {len(df)}  variaveis: {len(df.columns)}")
    print(f"periodo: {df.index[0]} ate {df.index[len(df) - 1]}")
    print()
    for c in df.columns:
        print(f"{c:18s} min {df[c].min():10.2f}  max {df[c].max():10.2f}")

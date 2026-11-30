import zipfile
import pandas as pd

ARQ_DADOS = "jena_climate_2009_2016.csv.zip"
COLUNAS_VENTO = ["wv (m/s)", "max. wv (m/s)"]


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


def limpar_vento(df):
    df = df.copy()
    for c in COLUNAS_VENTO:
        erros = df[c] == -9999
        df.loc[erros, c] = 0.0
    return df


def por_hora(df):
    df = df[df.index.minute == 0]
    df = df[~df.index.duplicated(keep="first")]

    horas = pd.date_range(df.index[0], df.index[len(df) - 1], freq="1h")
    faltando = len(horas) - len(df)
    df = df.reindex(horas)
    df = df.interpolate(method="time")
    return df, faltando


def preparar():
    bruto = ler_jena()
    limpo = limpar_vento(bruto)
    horario, faltando = por_hora(limpo)

    info = {}
    info["linhas_brutas"] = len(bruto)
    info["duplicadas"] = int(bruto.index.duplicated().sum())
    info["erros_vento"] = {}
    for c in COLUNAS_VENTO:
        info["erros_vento"][c] = int((bruto[c] == -9999).sum())
    info["horas"] = len(horario)
    info["horas_interpoladas"] = faltando
    return horario, info


if __name__ == "__main__":
    df, info = preparar()
    print(f"linhas brutas (10 min): {info['linhas_brutas']}  horarios duplicados: {info['duplicadas']}")
    for c in COLUNAS_VENTO:
        print(f"valores -9999 em {c}: {info['erros_vento'][c]} (trocados por 0)")
    print(f"horas: {info['horas']}  horas que faltavam e foram interpoladas: {info['horas_interpoladas']}")
    print(f"periodo: {df.index[0]} ate {df.index[len(df) - 1]}")
    print()
    for c in df.columns:
        print(f"{c:18s} min {df[c].min():10.2f}  max {df[c].max():10.2f}")

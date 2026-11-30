import zipfile
import numpy as np
import pandas as pd

ARQ_DADOS = "jena_climate_2009_2016.csv.zip"
COLUNAS_VENTO = ["wv (m/s)", "max. wv (m/s)"]

FIM_TREINO = "2014-12-31 23:00:00"
FIM_VALIDACAO = "2015-12-31 23:00:00"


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


def direcao_em_seno_cosseno(df):
    df = df.copy()
    radianos = df["wd (deg)"] * np.pi / 180
    df["wd sen"] = np.sin(radianos)
    df["wd cos"] = np.cos(radianos)
    df = df.drop(columns=["wd (deg)"])
    return df


def dividir(df):
    treino = df[:FIM_TREINO]
    resto = df[df.index > pd.Timestamp(FIM_TREINO)]
    validacao = resto[:FIM_VALIDACAO]
    teste = resto[resto.index > pd.Timestamp(FIM_VALIDACAO)]
    return treino, validacao, teste


def normalizar(treino, validacao, teste):
    media = treino.mean()
    desvio = treino.std()
    partes = []
    for parte in [treino, validacao, teste]:
        partes.append((parte - media) / desvio)
    return partes[0], partes[1], partes[2], media, desvio


def dados_modelo():
    df, info = preparar()
    df = direcao_em_seno_cosseno(df)
    treino, validacao, teste = dividir(df)
    tr, va, te, media, desvio = normalizar(treino, validacao, teste)
    d = {}
    d["treino"] = tr
    d["validacao"] = va
    d["teste"] = te
    d["media"] = media
    d["desvio"] = desvio
    d["colunas"] = list(df.columns)
    return d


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

    print()
    d = dados_modelo()
    for nome in ["treino", "validacao", "teste"]:
        parte = d[nome]
        print(f"{nome:10s} {len(parte):6d} horas  {parte.index[0]} ate {parte.index[len(parte) - 1]}")
    print(f"variaveis de entrada: {len(d['colunas'])} (wd trocada por seno e cosseno)")

    print("\nmedia e desvio depois de normalizar (treino deve dar 0 e 1)")
    for nome in ["treino", "validacao", "teste"]:
        parte = d[nome]
        print(f"{nome:10s} media {parte.values.mean():+.3f}  desvio {parte.values.std():.3f}")

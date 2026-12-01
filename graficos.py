import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PASTA_FIGURAS = "resultados/figuras"


def salvar(nome):
    if not os.path.exists(PASTA_FIGURAS):
        os.makedirs(PASTA_FIGURAS)
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_FIGURAS, nome + ".pdf"))
    plt.savefig(os.path.join(PASTA_FIGURAS, nome + ".png"), dpi=150)
    plt.close()


def grafico_temperatura(df):
    fig, eixos = plt.subplots(1, 2, figsize=(9, 3), gridspec_kw={"width_ratios": [2, 1]})
    eixos[0].plot(df.index, df["T (degC)"], linewidth=0.3, color="#1f77b4")
    eixos[0].set_ylabel("temperatura (°C)")
    eixos[0].set_title("série completa (2009 a 2016)", fontsize=9)

    dias = df["T (degC)"]["2016-07-01":"2016-07-10"]
    eixos[1].plot(dias.index, dias.values, color="#d62728")
    eixos[1].set_title("10 dias de julho de 2016", fontsize=9)
    eixos[1].tick_params(axis="x", labelrotation=45, labelsize=7)
    salvar("temperatura")


def grafico_ciclo_diario(medias, variaveis):
    fig, eixos = plt.subplots(1, len(variaveis), figsize=(3 * len(variaveis), 2.6))
    i = 0
    while i < len(variaveis):
        eixos[i].plot(medias[variaveis[i]], "o-", markersize=3)
        eixos[i].set_title(variaveis[i], fontsize=9)
        eixos[i].set_xlabel("hora do dia")
        eixos[i].set_xticks([0, 6, 12, 18, 23])
        i += 1
    salvar("ciclo_diario")


def grafico_correlacao(corr):
    nomes = []
    for c in corr.columns:
        nomes.append(c.split(" (")[0])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(nomes)))
    ax.set_xticklabels(nomes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(nomes)))
    ax.set_yticklabels(nomes, fontsize=8)
    plt.colorbar(im, ax=ax, label="correlação de Pearson")
    salvar("correlacao")


def grafico_perdas(historicos):
    nomes = list(historicos.keys())
    fig, eixos = plt.subplots(1, len(nomes), figsize=(4 * len(nomes), 3))
    i = 0
    while i < len(nomes):
        h = historicos[nomes[i]]
        epocas = []
        e = 1
        while e <= len(h["treino"]):
            epocas.append(e)
            e += 1
        eixos[i].plot(epocas, h["treino"], "o-", markersize=3, label="treino")
        eixos[i].plot(epocas, h["validacao"], "o-", markersize=3, label="validação")
        eixos[i].axvline(h["melhor_epoca"], color="gray", linestyle="--", linewidth=1)
        eixos[i].set_title(nomes[i], fontsize=9)
        eixos[i].set_xlabel("época")
        eixos[i].set_ylabel("perda (MSE)")
        eixos[i].legend(fontsize=8)
        i += 1
    salvar("perdas")

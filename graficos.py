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


def grafico_mse_horizonte(mse):
    fig, ax = plt.subplots(figsize=(4, 3))
    for nome in mse:
        horas = []
        h = 1
        while h <= len(mse[nome]):
            horas.append(h)
            h += 1
        ax.plot(horas, mse[nome], "o-", markersize=3, label=nome)
    ax.set_xlabel("horas à frente")
    ax.set_ylabel("MSE no teste")
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.legend(fontsize=8)
    salvar("mse_horizonte")


def grafico_exemplos(exemplos):
    fig, eixos = plt.subplots(1, len(exemplos), figsize=(4.5 * len(exemplos), 3), sharey=True)
    i = 0
    while i < len(exemplos):
        e = exemplos[i]
        m = len(e["entrada"])
        passado = []
        futuro = []
        h = -m + 1
        while h <= 0:
            passado.append(h)
            h += 1
        h = 1
        while h <= len(e["real"]):
            futuro.append(h)
            h += 1
        eixos[i].plot(passado, e["entrada"], color="black", label="janela")
        eixos[i].plot(futuro, e["real"], color="black", linestyle="--", label="real")
        eixos[i].plot(futuro, e["transformer"], color="#d62728", label="transformer")
        eixos[i].plot(futuro, e["persistência"], color="gray", label="persistência")
        eixos[i].axvline(0.5, color="gray", linewidth=0.8)
        eixos[i].set_title("previsão a partir de " + e["inicio"][:16], fontsize=9)
        eixos[i].set_xlabel("horas em relação ao fim da janela")
        i += 1
    eixos[0].set_ylabel("temperatura (°C)")
    eixos[0].legend(fontsize=7)
    salvar("previsoes_24h")


def grafico_mapas(medias, nome, titulo):
    blocos = len(medias)
    cabecas = medias[0].shape[0]
    m = medias[0].shape[1]
    fig, eixos = plt.subplots(blocos, cabecas, figsize=(1.6 * cabecas, 1.7 * blocos + 0.4), squeeze=False)
    b = 0
    while b < blocos:
        c = 0
        while c < cabecas:
            ax = eixos[b][c]
            ax.imshow(medias[b][c].numpy(), cmap="viridis", extent=[-(m - 1) - 0.5, 0.5, 0.5, -(m - 1) - 0.5])
            ax.set_title(f"bloco {b + 1}, cabeça {c + 1}", fontsize=6)
            ax.tick_params(labelsize=5)
            c += 1
        b += 1
    fig.suptitle(titulo + " (eixo horizontal: token consultado, vertical: token que consulta, 0 = último)", fontsize=7)
    salvar(nome)


def grafico_defasagem(ultimo_bloco, nome, titulo):
    cabecas = ultimo_bloco.shape[0]
    m = ultimo_bloco.shape[1]
    fig, ax = plt.subplots(figsize=(5, 2.8))
    c = 0
    while c < cabecas:
        linha = ultimo_bloco[c, m - 1].tolist()
        defasagens = []
        pesos = []
        i = 0
        while i < m:
            defasagens.append(m - 1 - i)
            pesos.append(linha[i])
            i += 1
        ax.plot(defasagens, pesos, label=f"cabeça {c + 1}", linewidth=1)
        c += 1
    ax.set_xlabel("defasagem (horas antes do último token)")
    ax.set_ylabel("peso de atenção")
    ax.set_title(titulo + ": atenção do último token no último bloco", fontsize=8)
    ax.legend(fontsize=6, ncol=2)
    salvar(nome)

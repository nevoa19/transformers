import json
import torch
from dados import dados_modelo
from janelas import Janelas, HORIZONTE_PROXIMO, HORIZONTE_24H
from avaliacao import NOMES
from previsoes import carregar_modelo
from graficos import grafico_mapas, grafico_defasagem

QUANTIDADE_JANELAS = 1000
SEMENTE = 42


def pesos_medios(modelo, parte, m, horizonte):
    janelas = Janelas(parte, m, horizonte)
    gerador = torch.Generator()
    gerador.manual_seed(SEMENTE)
    indices = torch.randperm(len(janelas), generator=gerador)[:QUANTIDADE_JANELAS]

    entradas = []
    for i in indices.tolist():
        x, y = janelas[i]
        entradas.append(x)
    x = torch.stack(entradas)

    with torch.no_grad():
        y, pesos = modelo(x, devolver_pesos=True)

    medias = []
    for p in pesos:
        medias.append(p.mean(dim=0))
    return medias


def resumo_ultimo_token(medias):
    ultimo_bloco = medias[len(medias) - 1]
    cabecas, m, _ = ultimo_bloco.shape
    print(f"atencao do ultimo token no bloco {len(medias)} (defasagem 0 = o proprio ultimo token)")
    c = 0
    while c < cabecas:
        linha = ultimo_bloco[c, m - 1]
        maior = int(linha.argmax())
        defasagem = m - 1 - maior
        ultimas6 = float(linha[m - 6:].sum())
        print(f"  cabeca {c + 1}: maior peso na defasagem {defasagem:2d} h ({float(linha[maior]):.2f})  |  peso nas ultimas 6 h: {ultimas6:.2f}")
        c += 1


if __name__ == "__main__":
    d = dados_modelo()
    arq = open("resultados/avaliacao.json", encoding="utf-8")
    avaliacao = json.load(arq)
    arq.close()

    for horizonte in [HORIZONTE_PROXIMO, HORIZONTE_24H]:
        info = avaliacao[NOMES[horizonte]]
        m = info["configuracao"]["m"]
        modelo = carregar_modelo(d, info, horizonte)
        medias = pesos_medios(modelo, d["teste"], m, horizonte)

        print(f"\n=== {NOMES[horizonte]}: media dos pesos em {QUANTIDADE_JANELAS} janelas do teste")
        print(f"{len(medias)} bloco(s), {medias[0].shape[0]} cabecas, mapas {m} x {m}")
        resumo_ultimo_token(medias)

        sufixo = str(horizonte) + "h"
        grafico_mapas(medias, "mapas_" + sufixo, NOMES[horizonte])
        grafico_defasagem(medias[len(medias) - 1], "defasagem_" + sufixo, NOMES[horizonte])
    print("\nfiguras salvas em resultados/figuras/")

import copy
import time
import torch
import torch.nn as nn
from dados import dados_modelo
from janelas import criar_loader, HORIZONTE_PROXIMO, HORIZONTE_24H
from modelo import Codificador, contar_parametros
from graficos import grafico_perdas

SEMENTE = 42


def escolher_dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def perda_media(modelo, loader, funcao_perda, dispositivo):
    modelo.eval()
    soma = 0.0
    quantidade = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(dispositivo)
            y = y.to(dispositivo)
            perda = funcao_perda(modelo(x), y)
            soma = soma + perda.item() * len(x)
            quantidade = quantidade + len(x)
    return soma / quantidade


def treinar(modelo, loader_tr, loader_val, epocas, lr, dispositivo, mostrar=True):
    modelo.to(dispositivo)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=lr)
    funcao_perda = nn.MSELoss()

    hist = {"treino": [], "validacao": [], "tempo_epoca": []}
    melhor_perda = None
    melhor_epoca = 0
    melhor_estado = None

    epoca = 1
    while epoca <= epocas:
        t0 = time.time()
        modelo.train()
        soma = 0.0
        quantidade = 0
        for x, y in loader_tr:
            x = x.to(dispositivo)
            y = y.to(dispositivo)
            otimizador.zero_grad()
            perda = funcao_perda(modelo(x), y)
            perda.backward()
            otimizador.step()
            soma = soma + perda.item() * len(x)
            quantidade = quantidade + len(x)

        perda_tr = soma / quantidade
        perda_val = perda_media(modelo, loader_val, funcao_perda, dispositivo)
        hist["treino"].append(perda_tr)
        hist["validacao"].append(perda_val)
        hist["tempo_epoca"].append(time.time() - t0)

        if melhor_perda is None or perda_val < melhor_perda:
            melhor_perda = perda_val
            melhor_epoca = epoca
            melhor_estado = copy.deepcopy(modelo.state_dict())

        if mostrar:
            print(f"epoca {epoca:2d} | treino {perda_tr:.4f} | validacao {perda_val:.4f} | {hist['tempo_epoca'][epoca - 1]:.1f}s")
        epoca += 1

    modelo.load_state_dict(melhor_estado)
    hist["melhor_epoca"] = melhor_epoca
    hist["melhor_perda_val"] = melhor_perda
    return hist


def treinar_objetivo(d, horizonte, m, n, cabecas, blocos, epocas, lr, lote, dispositivo, mostrar=True):
    torch.manual_seed(SEMENTE)
    modelo = Codificador(len(d["colunas"]), m, n, cabecas, blocos, horizonte)
    loader_tr = criar_loader(d["treino"], m, horizonte, lote, True, SEMENTE)
    loader_val = criar_loader(d["validacao"], m, horizonte, 1024, False)
    hist = treinar(modelo, loader_tr, loader_val, epocas, lr, dispositivo, mostrar)
    return modelo, hist


if __name__ == "__main__":
    dispositivo = escolher_dispositivo()
    print(f"dispositivo: {dispositivo}")
    d = dados_modelo()

    historicos = {}
    nomes = {HORIZONTE_PROXIMO: "próximo token", HORIZONTE_24H: "24 horas"}
    for horizonte in [HORIZONTE_PROXIMO, HORIZONTE_24H]:
        print(f"\n=== objetivo: {nomes[horizonte]} (m = 48, n = 64, 4 cabecas, 2 blocos)")
        modelo, hist = treinar_objetivo(d, horizonte, 48, 64, 4, 2, 10, 0.001, 256, dispositivo)
        print(f"parametros: {contar_parametros(modelo)} | melhor epoca: {hist['melhor_epoca']} (validacao {hist['melhor_perda_val']:.4f})")
        historicos[nomes[horizonte]] = hist

    grafico_perdas(historicos)
    print("\ncurva de perda salva em resultados/figuras/perdas")

import json
import torch
from dados import dados_modelo
from janelas import criar_loader, HORIZONTE_PROXIMO, HORIZONTE_24H
from avaliacao import prever_baselines, NOMES
from previsoes import carregar_modelo

SEMENTE = 42
RUIDOS = [0.05, 0.1, 0.2, 0.5]
VARIAVEIS_ZERADAS = ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)"]


def mse_com_alteracao(modelo, parte, m, horizonte, alterar):
    loader = criar_loader(parte, m, horizonte, 1024, False)
    gerador = torch.Generator()
    gerador.manual_seed(SEMENTE)
    soma_modelo = 0.0
    soma_pers = 0.0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = alterar(x, gerador)
            persistencia, dia_anterior = prever_baselines(x, horizonte)
            soma_modelo = soma_modelo + ((modelo(x) - y) ** 2).sum().item()
            soma_pers = soma_pers + ((persistencia - y) ** 2).sum().item()
            total = total + y.numel()
    return soma_modelo / total, soma_pers / total


def sem_alteracao(x, gerador):
    return x


def ruido(sigma):
    def alterar(x, gerador):
        return x + torch.randn(x.shape, generator=gerador) * sigma
    return alterar


def zerar(coluna):
    def alterar(x, gerador):
        x = x.clone()
        x[:, :, coluna] = 0.0
        return x
    return alterar


if __name__ == "__main__":
    d = dados_modelo()
    arq = open("resultados/avaliacao.json", encoding="utf-8")
    avaliacao = json.load(arq)
    arq.close()

    casos = [["sem perturbacao", sem_alteracao]]
    for s in RUIDOS:
        casos.append([f"ruido {s} dp", ruido(s)])
    for v in VARIAVEIS_ZERADAS:
        casos.append([f"{v.split(' (')[0]} na media", zerar(d["colunas"].index(v))])

    for horizonte in [HORIZONTE_PROXIMO, HORIZONTE_24H]:
        info = avaliacao[NOMES[horizonte]]
        modelo = carregar_modelo(d, info, horizonte)
        print(f"\n=== {NOMES[horizonte]}: MSE no teste com a entrada alterada")
        print(f"{'':18s} {'transformer':>12s} {'persistencia':>13s}")
        print(f"{'avaliacao.py':18s} {info['mse_teste']['transformer']:12.4f} {info['mse_teste']['persistência']:13.4f}")
        for nome, alterar in casos:
            mse_t, mse_p = mse_com_alteracao(modelo, d["teste"], info["configuracao"]["m"], horizonte, alterar)
            print(f"{nome:18s} {mse_t:12.4f} {mse_p:13.4f}")

import json
import os
import torch
import torch.nn as nn
from dados import dados_modelo
from janelas import criar_loader, HORIZONTE_PROXIMO, HORIZONTE_24H
from modelo import contar_parametros
from treino import escolher_dispositivo, treinar_objetivo, SEMENTE
from tabelas import numero_br, salvar_tabela
from graficos import grafico_perdas

EPOCAS_FINAL = 30
LR = 0.001
LOTE = 256
NOMES = {HORIZONTE_PROXIMO: "próximo token", HORIZONTE_24H: "24 horas"}


def ler_escolhidos():
    arq = open("resultados/busca.json", encoding="utf-8")
    busca = json.load(arq)
    arq.close()
    escolhidos = {}
    for horizonte in [HORIZONTE_PROXIMO, HORIZONTE_24H]:
        escolhidos[horizonte] = busca[NOMES[horizonte]]["escolhido"]
    return escolhidos


def prever_baselines(x, horizonte):
    ultimo = x[:, -1:, :]
    persistencia = ultimo.repeat(1, horizonte, 1)

    m = x.shape[1]
    inicio = m - 24
    dia_anterior = x[:, inicio:inicio + horizonte, :]
    return persistencia, dia_anterior


def mse_teste(modelo, parte, m, horizonte, dispositivo):
    loader = criar_loader(parte, m, horizonte, 1024, False)
    funcao = nn.MSELoss(reduction="sum")
    somas = {"transformer": 0.0, "persistência": 0.0, "dia anterior": 0.0}
    total = 0
    modelo.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(dispositivo)
            y = y.to(dispositivo)
            persistencia, dia_anterior = prever_baselines(x, horizonte)
            somas["transformer"] = somas["transformer"] + funcao(modelo(x), y).item()
            somas["persistência"] = somas["persistência"] + funcao(persistencia, y).item()
            somas["dia anterior"] = somas["dia anterior"] + funcao(dia_anterior, y).item()
            total = total + y.numel()
    mse = {}
    for nome in somas:
        mse[nome] = somas[nome] / total
    return mse


if __name__ == "__main__":
    dispositivo = escolher_dispositivo()
    print(f"dispositivo: {dispositivo}")
    d = dados_modelo()
    escolhidos = ler_escolhidos()

    if not os.path.exists("resultados/modelos"):
        os.makedirs("resultados/modelos")

    saida = {}
    historicos = {}
    linhas = []
    for horizonte in [HORIZONTE_PROXIMO, HORIZONTE_24H]:
        c = escolhidos[horizonte]
        print(f"\n=== objetivo: {NOMES[horizonte]} (m {c['m']}, n {c['n']}, {c['cabecas']} cabecas, {c['blocos']} blocos, {EPOCAS_FINAL} epocas)")
        modelo, hist = treinar_objetivo(d, horizonte, c["m"], c["n"], c["cabecas"], c["blocos"],
                                        EPOCAS_FINAL, LR, LOTE, dispositivo)
        print(f"melhor epoca: {hist['melhor_epoca']} (validacao {hist['melhor_perda_val']:.4f})")

        mse = mse_teste(modelo, d["teste"], c["m"], horizonte, dispositivo)
        print("MSE no teste (dados normalizados)")
        for nome in mse:
            print(f"  {nome:14s} {mse[nome]:.4f}")
        reducao = 1 - mse["transformer"] / mse["persistência"]
        print(f"  reducao em relacao a persistencia: {100 * reducao:.1f}%")

        nome_arq = "resultados/modelos/transformer_" + str(horizonte) + "h.pt"
        torch.save(modelo.state_dict(), nome_arq)

        saida[NOMES[horizonte]] = {"configuracao": c, "parametros": contar_parametros(modelo),
                                   "historico": hist, "mse_teste": mse, "arquivo_modelo": nome_arq}
        historicos[NOMES[horizonte]] = hist
        linhas.append([NOMES[horizonte], numero_br(mse["transformer"], 4), numero_br(mse["persistência"], 4),
                       numero_br(mse["dia anterior"], 4), numero_br(100 * reducao, 1) + "\\%"])

    arq = open("resultados/avaliacao.json", "w", encoding="utf-8")
    json.dump(saida, arq, indent=2, ensure_ascii=False)
    arq.close()
    salvar_tabela("teste", ["Objetivo", "Transformer", "Persistência", "Dia anterior", "Redução"], linhas,
                  "MSE no teste (dados normalizados). A redução compara o Transformer com a persistência.", "tab:teste")
    grafico_perdas(historicos)
    print("\nresultados salvos em resultados/avaliacao.json, resultados/tabelas/teste.tex e resultados/modelos/")

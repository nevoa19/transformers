import json
import os
import random
import time
from dados import dados_modelo
from janelas import HORIZONTE_PROXIMO, HORIZONTE_24H
from modelo import contar_parametros
from treino import escolher_dispositivo, treinar_objetivo
from tabelas import numero_br, salvar_tabela

VALORES_M = [24, 48, 96]
VALORES_N = [32, 64, 128]
VALORES_CABECAS = [2, 4, 8]
VALORES_BLOCOS = [1, 2, 3]

SORTEIOS = 20
EPOCAS_BUSCA = 12
LR = 0.001
LOTE = 256


def sortear_configuracoes(quantidade, semente):
    todas = []
    for m in VALORES_M:
        for n in VALORES_N:
            for c in VALORES_CABECAS:
                for b in VALORES_BLOCOS:
                    todas.append({"m": m, "n": n, "cabecas": c, "blocos": b})
    sorteio = random.Random(semente)
    sorteio.shuffle(todas)
    escolhidas = []
    i = 0
    while i < quantidade:
        escolhidas.append(todas[i])
        i += 1
    return escolhidas, len(todas)


def buscar(d, horizonte, configuracoes, dispositivo):
    resultados = []
    i = 0
    while i < len(configuracoes):
        c = configuracoes[i]
        t0 = time.time()
        modelo, hist = treinar_objetivo(d, horizonte, c["m"], c["n"], c["cabecas"], c["blocos"],
                                        EPOCAS_BUSCA, LR, LOTE, dispositivo, mostrar=False)
        r = dict(c)
        r["parametros"] = contar_parametros(modelo)
        r["perda_val"] = hist["melhor_perda_val"]
        r["melhor_epoca"] = hist["melhor_epoca"]
        r["tempo"] = time.time() - t0
        resultados.append(r)
        print(f"[{i + 1:2d}/{len(configuracoes)}] m {c['m']:3d} n {c['n']:3d} cabecas {c['cabecas']} blocos {c['blocos']} | "
              f"validacao {r['perda_val']:.4f} (epoca {r['melhor_epoca']:2d}) | {r['parametros']:7d} param | {r['tempo']:.0f}s")
        i += 1
    return resultados


def melhor(resultados):
    escolhido = resultados[0]
    for r in resultados:
        if r["perda_val"] < escolhido["perda_val"]:
            escolhido = r
    return escolhido


def tabela_busca(todos, nome_objetivos):
    linhas = []
    i = 0
    while i < len(todos[0]):
        a = todos[0][i]
        b = todos[1][i]
        linhas.append([str(a["m"]), str(a["n"]), str(a["cabecas"]), str(a["blocos"]),
                       numero_br(a["parametros"], 0), numero_br(a["perda_val"], 4), numero_br(b["perda_val"], 4)])
        i += 1
    salvar_tabela("busca", ["$m$", "$n$", "cabeças", "blocos", "parâmetros (1 h)", "val. " + nome_objetivos[0], "val. " + nome_objetivos[1]],
                  linhas, "Busca aleatória de hiperparâmetros. Menor perda de validação (MSE) em " + str(EPOCAS_BUSCA) + " épocas.",
                  "tab:busca")


if __name__ == "__main__":
    dispositivo = escolher_dispositivo()
    print(f"dispositivo: {dispositivo}")
    d = dados_modelo()

    configuracoes, total = sortear_configuracoes(SORTEIOS, 42)
    print(f"{SORTEIOS} configuracoes sorteadas de {total} possiveis, {EPOCAS_BUSCA} epocas cada")

    nomes = {HORIZONTE_PROXIMO: "próximo token", HORIZONTE_24H: "24 horas"}
    saida = {}
    todos = []
    for horizonte in [HORIZONTE_PROXIMO, HORIZONTE_24H]:
        print(f"\n=== objetivo: {nomes[horizonte]}")
        resultados = buscar(d, horizonte, configuracoes, dispositivo)
        escolhido = melhor(resultados)
        print(f"melhor: m {escolhido['m']} n {escolhido['n']} cabecas {escolhido['cabecas']} blocos {escolhido['blocos']} (validacao {escolhido['perda_val']:.4f})")
        saida[nomes[horizonte]] = {"resultados": resultados, "escolhido": escolhido}
        todos.append(resultados)

    if not os.path.exists("resultados"):
        os.makedirs("resultados")
    arq = open("resultados/busca.json", "w", encoding="utf-8")
    json.dump(saida, arq, indent=2, ensure_ascii=False)
    arq.close()
    tabela_busca(todos, ["1 h", "24 h"])
    print("\nresultados salvos em resultados/busca.json e resultados/tabelas/busca.tex")

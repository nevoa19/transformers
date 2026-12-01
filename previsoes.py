import json
import torch
from dados import dados_modelo
from janelas import criar_loader, HORIZONTE_PROXIMO, HORIZONTE_24H
from modelo import Codificador
from avaliacao import prever_baselines, NOMES
from tabelas import numero_br, salvar_tabela
from graficos import grafico_mse_horizonte, grafico_exemplos

NOMES_MODELOS = ["transformer", "persistência", "dia anterior"]


def carregar_modelo(d, info, horizonte):
    c = info["configuracao"]
    modelo = Codificador(len(d["colunas"]), c["m"], c["n"], c["cabecas"], c["blocos"], horizonte)
    modelo.load_state_dict(torch.load(info["arquivo_modelo"], map_location="cpu"))
    modelo.eval()
    return modelo


def todas_previsoes(modelo, parte, m, horizonte):
    loader = criar_loader(parte, m, horizonte, 1024, False)
    previsoes = {}
    for nome in NOMES_MODELOS:
        previsoes[nome] = []
    reais = []
    with torch.no_grad():
        for x, y in loader:
            persistencia, dia_anterior = prever_baselines(x, horizonte)
            previsoes["transformer"].append(modelo(x))
            previsoes["persistência"].append(persistencia)
            previsoes["dia anterior"].append(dia_anterior)
            reais.append(y)
    for nome in NOMES_MODELOS:
        previsoes[nome] = torch.cat(previsoes[nome])
    return previsoes, torch.cat(reais)


def desnormalizar(valores, d):
    media = torch.tensor(d["media"].values, dtype=torch.float32)
    desvio = torch.tensor(d["desvio"].values, dtype=torch.float32)
    return valores * desvio + media


def mae_por_variavel(previsoes, reais, d):
    reais_orig = desnormalizar(reais, d)
    mae = {}
    for nome in NOMES_MODELOS:
        erro = (desnormalizar(previsoes[nome], d) - reais_orig).abs()
        mae[nome] = erro.mean(dim=(0, 1)).tolist()
    return mae


def mse_por_passo(previsoes, reais):
    mse = {}
    for nome in NOMES_MODELOS:
        mse[nome] = ((previsoes[nome] - reais) ** 2).mean(dim=(0, 2)).tolist()
    return mse


if __name__ == "__main__":
    d = dados_modelo()
    arq = open("resultados/avaliacao.json", encoding="utf-8")
    avaliacao = json.load(arq)
    arq.close()

    colunas = d["colunas"]
    mae_objetivos = {}
    for horizonte in [HORIZONTE_PROXIMO, HORIZONTE_24H]:
        info = avaliacao[NOMES[horizonte]]
        modelo = carregar_modelo(d, info, horizonte)
        previsoes, reais = todas_previsoes(modelo, d["teste"], info["configuracao"]["m"], horizonte)
        mae = mae_por_variavel(previsoes, reais, d)
        mae_objetivos[horizonte] = mae

        print(f"\n=== {NOMES[horizonte]}: erro absoluto medio no teste, nas unidades originais")
        print(f"{'':18s} {'transformer':>12s} {'persistencia':>13s} {'dia anterior':>13s} {'T/pers.':>8s}")
        i = 0
        while i < len(colunas):
            razao = mae["transformer"][i] / mae["persistência"][i]
            print(f"{colunas[i]:18s} {mae['transformer'][i]:12.3f} {mae['persistência'][i]:13.3f} {mae['dia anterior'][i]:13.3f} {razao:8.2f}")
            i += 1

        if horizonte == HORIZONTE_24H:
            mse = mse_por_passo(previsoes, reais)
            print("\nMSE por hora a frente (transformer)")
            print(f"1 h: {mse['transformer'][0]:.3f}  6 h: {mse['transformer'][5]:.3f}  12 h: {mse['transformer'][11]:.3f}  24 h: {mse['transformer'][23]:.3f}")
            grafico_mse_horizonte(mse)

            temperatura = colunas.index("T (degC)")
            m = info["configuracao"]["m"]
            indice_tempo = d["teste"].index
            exemplos = []
            for inicio in [1000, 5000]:
                x_real = desnormalizar(torch.tensor(d["teste"].values[inicio:inicio + m], dtype=torch.float32), d)[:, temperatura]
                exemplos.append({
                    "inicio": str(indice_tempo[inicio + m]),
                    "entrada": x_real.tolist(),
                    "real": desnormalizar(reais[inicio], d)[:, temperatura].tolist(),
                    "transformer": desnormalizar(previsoes["transformer"][inicio], d)[:, temperatura].tolist(),
                    "persistência": desnormalizar(previsoes["persistência"][inicio], d)[:, temperatura].tolist(),
                })
            grafico_exemplos(exemplos)

    linhas = []
    i = 0
    while i < len(colunas):
        linha = [colunas[i].replace("%", "\\%").replace("**", "^")]
        for horizonte in [HORIZONTE_PROXIMO, HORIZONTE_24H]:
            mae = mae_objetivos[horizonte]
            linha.append(numero_br(mae["transformer"][i], 2))
            linha.append(numero_br(mae["persistência"][i], 2))
        linhas.append(linha)
        i += 1
    salvar_tabela("mae_variaveis", ["Variável", "1 h Transf.", "1 h Pers.", "24 h Transf.", "24 h Pers."], linhas,
                  "Erro absoluto médio no teste, nas unidades originais de cada variável.", "tab:mae")
    print("\ntabela e figuras salvas em resultados/")

from dados import preparar
from tabelas import numero_br, salvar_tabela
from graficos import grafico_temperatura, grafico_ciclo_diario, grafico_correlacao

VARIAVEIS_CICLO = ["T (degC)", "rh (%)", "p (mbar)", "wv (m/s)"]


def tabela_estatisticas(df):
    linhas = []
    for c in df.columns:
        v = df[c]
        linhas.append([c.replace("%", "\\%").replace("**", "^"), numero_br(v.mean()), numero_br(v.median()),
                       numero_br(v.std()), numero_br(v.min()), numero_br(v.max())])
        print(f"{c:18s} media {v.mean():9.2f}  mediana {v.median():9.2f}  dp {v.std():8.2f}")
    salvar_tabela("estatisticas", ["Variável", "Média", "Mediana", "Desv. pad.", "Mín.", "Máx."], linhas,
                  "Estatísticas descritivas das 14 variáveis (dados por hora, 2009 a 2016).", "tab:estatisticas")


def ciclo_diario(df):
    medias = df.groupby(df.index.hour).mean()
    print("\namplitude do ciclo diario (maior media por hora - menor media por hora)")
    for c in VARIAVEIS_CICLO:
        maior = medias[c].max()
        menor = medias[c].min()
        print(f"{c:18s} {maior - menor:8.2f}  (pico as {medias[c].idxmax()}h, minimo as {medias[c].idxmin()}h)")
    return medias


def correlacoes_fortes(corr, limite):
    print(f"\npares com |correlacao| >= {limite}")
    colunas = list(corr.columns)
    i = 0
    while i < len(colunas):
        j = i + 1
        while j < len(colunas):
            r = corr.iloc[i, j]
            if r >= limite or r <= -limite:
                print(f"{colunas[i]:18s} x {colunas[j]:18s} {r:+.3f}")
            j += 1
        i += 1


if __name__ == "__main__":
    df, info = preparar()
    print("=== estatisticas descritivas")
    tabela_estatisticas(df)

    medias = ciclo_diario(df)
    corr = df.corr()
    correlacoes_fortes(corr, 0.95)

    grafico_temperatura(df)
    grafico_ciclo_diario(medias, VARIAVEIS_CICLO)
    grafico_correlacao(corr)
    print("\ntabela e figuras salvas em resultados/")

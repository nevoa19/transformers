import os

PASTA_TABELAS = "resultados/tabelas"


def numero_br(valor, casas=2):
    texto = f"{valor:,.{casas}f}"
    texto = texto.replace(",", "X").replace(".", ",").replace("X", ".")
    return texto


def salvar_tabela(nome, cabecalho, linhas, legenda, rotulo, colunas=None):
    if not os.path.exists(PASTA_TABELAS):
        os.makedirs(PASTA_TABELAS)
    if colunas is None:
        colunas = "l"
        i = 1
        while i < len(cabecalho):
            colunas = colunas + "c"
            i += 1

    texto = "\\begin{table}[H]\n\\centering\n"
    texto = texto + "\\caption{" + legenda + "}\n\\label{" + rotulo + "}\n"
    texto = texto + "\\begin{tabular}{" + colunas + "}\n\\hline\n"
    texto = texto + " & ".join(cabecalho) + " \\\\\n\\hline\n"
    for linha in linhas:
        texto = texto + " & ".join(linha) + " \\\\\n"
    texto = texto + "\\hline\n\\end{tabular}\n\\end{table}\n"

    arq = open(os.path.join(PASTA_TABELAS, nome + ".tex"), "w", encoding="utf-8")
    arq.write(texto)
    arq.close()

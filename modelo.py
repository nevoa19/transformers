import math
import torch
import torch.nn as nn


def codificacao_posicional(m, n):
    pe = torch.zeros(m, n)
    pos = 0
    while pos < m:
        i = 0
        while i < n:
            angulo = pos / (10000 ** (i / n))
            pe[pos, i] = math.sin(angulo)
            if i + 1 < n:
                pe[pos, i + 1] = math.cos(angulo)
            i += 2
        pos += 1
    return pe


class AtencaoMultiCabeca(nn.Module):
    def __init__(self, n, cabecas):
        super().__init__()
        self.cabecas = cabecas
        self.d = n // cabecas
        self.q = nn.Linear(n, n)
        self.k = nn.Linear(n, n)
        self.v = nn.Linear(n, n)
        self.saida = nn.Linear(n, n)

    def separar(self, x):
        lote, m, n = x.shape
        return x.view(lote, m, self.cabecas, self.d).transpose(1, 2)

    def forward(self, x):
        lote, m, n = x.shape
        q = self.separar(self.q(x))
        k = self.separar(self.k(x))
        v = self.separar(self.v(x))

        notas = q @ k.transpose(-2, -1) / math.sqrt(self.d)
        pesos = torch.softmax(notas, dim=-1)
        z = pesos @ v

        z = z.transpose(1, 2).reshape(lote, m, n)
        return self.saida(z), pesos


class BlocoCodificador(nn.Module):
    def __init__(self, n, cabecas, dropout):
        super().__init__()
        self.atencao = AtencaoMultiCabeca(n, cabecas)
        self.norma1 = nn.LayerNorm(n)
        self.ffn = nn.Sequential(nn.Linear(n, 4 * n), nn.ReLU(), nn.Linear(4 * n, n))
        self.norma2 = nn.LayerNorm(n)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        a, pesos = self.atencao(x)
        x = self.norma1(x + self.dropout(a))
        x = self.norma2(x + self.dropout(self.ffn(x)))
        return x, pesos


class Codificador(nn.Module):
    def __init__(self, variaveis, m, n, cabecas, blocos, horizonte, dropout=0.1):
        super().__init__()
        self.variaveis = variaveis
        self.horizonte = horizonte
        self.projecao = nn.Linear(variaveis, n)
        self.register_buffer("posicao", codificacao_posicional(m, n))
        self.blocos = nn.ModuleList()
        b = 0
        while b < blocos:
            self.blocos.append(BlocoCodificador(n, cabecas, dropout))
            b += 1
        self.previsao = nn.Linear(n, horizonte * variaveis)

    def forward(self, x, devolver_pesos=False):
        h = self.projecao(x) + self.posicao
        todos_pesos = []
        for bloco in self.blocos:
            h, pesos = bloco(h)
            todos_pesos.append(pesos)

        representacao = h[:, -1, :]
        y = self.previsao(representacao).view(-1, self.horizonte, self.variaveis)
        if devolver_pesos:
            return y, todos_pesos
        return y


def contar_parametros(modelo):
    total = 0
    for p in modelo.parameters():
        total = total + p.numel()
    return total


if __name__ == "__main__":
    torch.manual_seed(42)
    m = 48
    lote = 8
    x = torch.randn(lote, m, 15)

    for horizonte in [1, 24]:
        modelo = Codificador(variaveis=15, m=m, n=64, cabecas=4, blocos=2, horizonte=horizonte)
        y, pesos = modelo(x, devolver_pesos=True)
        print(f"\n=== horizonte {horizonte}")
        print(f"entrada {tuple(x.shape)} -> saida {tuple(y.shape)}")
        print(f"parametros: {contar_parametros(modelo)}")
        print(f"pesos de atencao: {len(pesos)} blocos, cada um {tuple(pesos[0].shape)} (lote, cabecas, m, m)")
        soma = pesos[0].sum(dim=-1)
        print(f"cada linha dos pesos soma 1: {torch.allclose(soma, torch.ones_like(soma))}")

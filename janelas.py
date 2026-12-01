import torch
from torch.utils.data import Dataset, DataLoader
from dados import dados_modelo

HORIZONTE_PROXIMO = 1
HORIZONTE_24H = 24


class Janelas(Dataset):
    def __init__(self, parte, m, horizonte):
        self.valores = torch.tensor(parte.values, dtype=torch.float32)
        self.m = m
        self.horizonte = horizonte
        self.quantidade = len(self.valores) - m - horizonte + 1

    def __len__(self):
        return self.quantidade

    def __getitem__(self, i):
        entrada = self.valores[i:i + self.m]
        alvo = self.valores[i + self.m:i + self.m + self.horizonte]
        return entrada, alvo


def criar_loader(parte, m, horizonte, lote, embaralhar, semente=42):
    gerador = torch.Generator()
    gerador.manual_seed(semente)
    return DataLoader(Janelas(parte, m, horizonte), batch_size=lote, shuffle=embaralhar, generator=gerador)


if __name__ == "__main__":
    d = dados_modelo()
    m = 48

    for horizonte in [HORIZONTE_PROXIMO, HORIZONTE_24H]:
        print(f"\n=== m = {m} tokens, horizonte = {horizonte} token(s)")
        for nome in ["treino", "validacao", "teste"]:
            j = Janelas(d[nome], m, horizonte)
            print(f"{nome:10s} {len(j):6d} janelas")

        j = Janelas(d["treino"], m, horizonte)
        entrada, alvo = j[0]
        print(f"entrada: {tuple(entrada.shape)}  alvo: {tuple(alvo.shape)}")

        prox_entrada, prox_alvo = j[m]
        igual = torch.equal(alvo[0], prox_entrada[0])
        print(f"o alvo da janela 0 e o primeiro token da janela {m}: {igual}")

        t0 = d["treino"].index[0]
        print(f"janela 0: entrada de {t0} ate {d['treino'].index[m - 1]}, alvo de {d['treino'].index[m]} ate {d['treino'].index[m + horizonte - 1]}")

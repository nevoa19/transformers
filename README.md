# Transformers em séries temporais

Mini-projeto 04 (IA): previsão de séries temporais da base Jena Climate (2009 a 2016) com um Transformer.

## Requisitos
- Python 3.10 ou superior
- numpy, pandas, matplotlib, torch

    pip install -r requirements.txt

## Dados
O arquivo `jena_climate_2009_2016.csv.zip` fica na raiz do projeto e é lido direto do zip.
São medições a cada 10 minutos de 14 variáveis meteorológicas.

## Como executar
    python dados.py

Lê a base, faz a limpeza e mostra o período e a faixa de valores de cada variável.

    python estatisticas.py

Análise estatística breve. Gera a tabela de estatísticas descritivas, a série da temperatura,
o ciclo diário médio de quatro variáveis e a matriz de correlação.

    python janelas.py

Mostra quantas janelas cada parte tem e confere se a entrada e o alvo estão alinhados.

    python modelo.py

Testa o codificador com dados aleatórios. Mostra o formato da saída, o número de parâmetros
e o formato dos pesos de atenção.

    python treino.py

Treina o modelo nos dois objetivos (m = 48, n = 64, 4 cabeças, 2 blocos, 10 épocas) e gera a curva de perda por época.

    python busca.py

Busca aleatória de hiperparâmetros nos dois objetivos. Leva cerca de 25 minutos numa GPU (RTX 5060).

    python avaliacao.py

Treina as configurações escolhidas na busca por 30 épocas, avalia no teste e compara com dois baselines.

    python previsoes.py

Usa os modelos salvos para analisar as previsões no teste. Gera o erro por variável nas unidades originais,
o MSE por hora à frente no objetivo de 24 h e dois exemplos de previsão da temperatura.

    python atencao.py

Mapas de atenção dos modelos salvos. Calcula a média dos pesos de cada bloco e cabeça em 1.000 janelas do teste.

    python teste_perturbacao.py

Avalia os modelos salvos no teste com a entrada alterada (ruído gaussiano ou uma variável trocada pela média).
Só mostra os resultados no terminal, não altera nada em `resultados/`.

## Preparação dos dados
- valores -9999 nas colunas de velocidade do vento (`wv` e `max. wv`) são erros de leitura e viram 0
- cada token é uma hora, usando a medição da hora cheia
- horários duplicados ficam com a primeira medição
- horas que faltam na base são preenchidas por interpolação linear no tempo
- a direção do vento (`wd`, em graus) vira seno e cosseno, para 359° e 1° ficarem próximos (15 variáveis de entrada)
- divisão cronológica: treino de 2009 a 2014, validação em 2015 e teste em 2016
- normalização (x - média) / desvio, com média e desvio calculados só no treino

## Janelas
- cada janela tem m tokens de 1 hora (duração L = m horas) com as 15 variáveis
- as janelas deslizam de 1 em 1 hora
- objetivo 1: o alvo é o token seguinte à janela
- objetivo 2: o alvo são os 24 tokens seguintes, que juntos representam 24 horas

## Saídas
Em `resultados/`:
- `tabelas/`: tabelas em LaTeX
- `figuras/`: figuras em pdf e png

## Modelo
Codificador Transformer em `modelo.py`, escrito sem usar o `nn.TransformerEncoder`, para ter acesso aos pesos de atenção de cada cabeça.
- projeção linear de cada token (15 variáveis) para um vetor de dimensão n
- soma da codificação posicional senoidal
- blocos codificadores com atenção multicabeça, conexão residual, normalização de camada e rede feed-forward (4n neurônios)
- a representação densa da janela é a saída do último token
- uma camada linear leva essa representação aos valores previstos (horizonte x 15)
- hiperparâmetros: m (tokens por janela), n (dimensão), número de cabeças e número de blocos

## Treino
- função de perda: erro quadrático médio (MSE) sobre todas as variáveis e todos os passos previstos
- otimizador Adam, taxa de aprendizado 0,001, lotes de 256 janelas, dropout 0,1
- a cada época mede a perda na validação e guarda os pesos da época com menor perda de validação
- usa GPU quando disponível

## Busca de hiperparâmetros
- valores possíveis: m em {24, 48, 96}, n em {32, 64, 128}, cabeças em {2, 4, 8} e blocos em {1, 2, 3} (81 combinações)
- 20 combinações sorteadas com semente 42, as mesmas para os dois objetivos
- cada combinação treina por 12 épocas e vale a menor perda de validação
- a escolhida de cada objetivo é a de menor perda de validação
- saídas: `resultados/busca.json` e `resultados/tabelas/busca.tex`

## Avaliação
- cada objetivo usa a configuração de menor perda de validação na busca, treinada por 30 épocas
- os pesos da melhor época na validação ficam em `resultados/modelos/`
- MSE no teste comparado com dois baselines
  - persistência: repete o último token da janela em todos os passos previstos
  - dia anterior: repete os valores das mesmas horas do dia anterior
- saídas: `resultados/avaliacao.json`, `resultados/tabelas/teste.tex` e a curva de perda final em `resultados/figuras/perdas`
- `previsoes.py` desfaz a normalização e mede o erro absoluto médio de cada variável (`resultados/tabelas/mae_variaveis.tex`)

## Mapas de atenção
- os pesos vêm da softmax de cada cabeça, devolvidos pelo próprio `modelo.py`
- média sobre 1.000 janelas do teste sorteadas com semente 42
- `mapas_1h` e `mapas_24h`: um mapa m x m por bloco e cabeça (linha = token que consulta, coluna = token consultado)
- `defasagem_1h` e `defasagem_24h`: peso que o último token dá a cada hora da janela, no último bloco

# Transformers em séries temporais

Mini-projeto 04 (IA): previsão de séries temporais da base Jena Climate (2009 a 2016) com um Transformer.

## Requisitos
- Python 3.10 ou superior

    pip install -r requirements.txt

## Dados
O arquivo `jena_climate_2009_2016.csv.zip` fica na raiz do projeto e é lido direto do zip.
São medições a cada 10 minutos de 14 variáveis meteorológicas.

## Como executar
    python dados.py

Lê a base, faz a limpeza e mostra o período e a faixa de valores de cada variável.

## Preparação dos dados
- valores -9999 nas colunas de velocidade do vento (`wv` e `max. wv`) são erros de leitura e viram 0
- cada token é uma hora, usando a medição da hora cheia
- horários duplicados ficam com a primeira medição
- horas que faltam na base são preenchidas por interpolação linear no tempo

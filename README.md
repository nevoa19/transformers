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

Lê a base e mostra o período e a faixa de valores de cada variável.

# Transformers em séries temporais

Mini-projeto 04 (IA): previsão de séries temporais da base Jena Climate (2009 a 2016) com um Transformer.

## Requisitos
- Python 3.10 ou superior
- pandas, matplotlib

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

## Preparação dos dados
- valores -9999 nas colunas de velocidade do vento (`wv` e `max. wv`) são erros de leitura e viram 0
- cada token é uma hora, usando a medição da hora cheia
- horários duplicados ficam com a primeira medição
- horas que faltam na base são preenchidas por interpolação linear no tempo

## Saídas
Em `resultados/`:
- `tabelas/`: tabelas em LaTeX
- `figuras/`: figuras em pdf e png

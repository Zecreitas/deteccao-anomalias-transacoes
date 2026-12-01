# Detecção de Anomalias em Transações com Cartão de Crédito

Projeto de machine learning para identificar transações fraudulentas em uma base real e altamente desbalanceada. O objetivo é comparar modelos de classificação, avaliar o desempenho na classe minoritária e interpretar previsões.

## Problema

A base contém transações normais (`Class = 0`) e fraudulentas (`Class = 1`). Como fraudes representam uma parcela muito pequena dos registros, a acurácia pode parecer alta mesmo quando o modelo não identifica nenhuma fraude. Por isso, a análise prioriza precisão, recall e F1-score da classe `1`, além de Average Precision e ROC AUC.

## Dados e preparação

O dataset é carregado diretamente da URL oficial usada no desafio:

<https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv>

O CSV não é versionado neste repositório. Na preparação, o projeto:
- cria `Amount_log` com `numpy.log1p` para reduzir a assimetria do valor;
- remove a coluna `Amount` original após a transformação;
- separa treino e teste com `train_test_split` e `stratify=y`;
- aplica `StandardScaler` dentro de pipelines, evitando ajustar o scaler com dados de teste;
- mantém o conjunto de teste sem reamostragem.

As colunas `V1` a `V28` já foram transformadas por PCA na base original.

## Modelos comparados

O notebook treina e compara:
- Regressão Logística com `class_weight="balanced"`;
- Random Forest com `class_weight="balanced"`;
- XGBoost com `scale_pos_weight` calculado a partir do conjunto de treino.

As métricas de precisão, recall e F1 da classe fraude, assim como ROC AUC e Average Precision, são geradas ao executar o notebook. **Os resultados não são preenchidos antecipadamente**, pois dependem da execução do ambiente.

## Limiar de decisão

Além do limiar padrão de 0,5, o notebook compara 0,3, 0,2 e 0,1. Reduzir o limiar pode aumentar o recall, mas também pode diminuir a precisão e aumentar os falsos positivos. A decisão final deve considerar o custo de deixar uma fraude passar e o custo de investigar alertas incorretos.

## Balanceamento e otimização

O projeto inclui:
- `GridSearchCV` com validação cruzada estratificada e seleção por recall;
- undersampling e oversampling aleatório aplicados dentro de pipelines, somente durante o treinamento.

## Explicabilidade

O notebook apresenta importância global das variáveis para Random Forest e XGBoost e usa SHAP para mostrar contribuições globais e explicar uma previsão individual. Como `V1` a `V28` são componentes transformados por PCA, sua interpretação direta no domínio financeiro é limitada.

## O que foi acrescentado / decisões do projeto

Em relação ao fluxo básico descrito no desafio, o notebook:
- organiza pré-processamento e modelo em pipelines para reduzir vazamento de dados;
- compara Average Precision, além de ROC AUC e métricas da classe fraude;
- demonstra o impacto de vários limiares;
- adiciona experimentos de undersampling e oversampling dentro de pipelines;
- usa validação cruzada estratificada e otimiza a regressão logística por recall;
- limita a amostra SHAP para manter a execução viável no Colab.

## Como executar

1. Abra `deteccao_anomalias_transacoes.ipynb` no Google Colab.
2. Execute as células em ordem, do início ao fim.
3. Aguarde o download da base pela URL. É necessário acesso à internet.
4. Confira as tabelas, matrizes de confusão e curvas geradas.
5. Revise a seção de conclusões no final do notebook e registre os resultados reais da sua execução.

## Estrutura

```text
deteccao-anomalias-transacoes/
├── deteccao_anomalias_transacoes.ipynb
└── README.md
```

## Tecnologias

- Python
- pandas e NumPy
- Matplotlib e Seaborn
- Scikit-learn
- XGBoost
- imbalanced-learn
- SHAP
- Google Colab

## Limitações

Este projeto é experimental e utiliza uma base histórica. O desempenho em dados reais pode mudar com o tempo. Um sistema de produção exigiria monitoramento, validação temporal, análise de custos, controle de falsos positivos e revisão periódica do modelo.

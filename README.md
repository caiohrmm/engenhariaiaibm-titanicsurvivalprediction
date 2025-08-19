## Titanic Survival Prediction — Projeto Prático (Certificação Engenharia da IA da IBM - Aprendizado de máquina com Python)

Este repositório contém um projeto prático da minha certificação de Engenharia da IA da IBM no curso de Aprendizado de máquina com Python. O objetivo é construir e otimizar modelos de classificação para prever a sobrevivência de passageiros do Titanic utilizando o conjunto de dados clássico.

### Objetivos de aprendizagem
- **Modelagem com scikit-learn**: construir modelos para um problema de classificação.
- **Pipelines**: combinar pré-processamento e modelo em um único fluxo reprodutível.
- **Validação e otimização**: aplicar validação cruzada e busca em grade de hiperparâmetros.
- **Interpretação**: analisar métricas e interpretar resultados do modelo.
- **Comparação de modelos**: comparar Random Forest e Regressão Logística.

### Conjunto de dados
- **Descrição**: dados de passageiros do Titanic com atributos como `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`, entre outros, e a variável-alvo `Survived`.
- **Tarefa**: prever `Survived` (0/1) a partir dos atributos disponíveis.

### Abordagem de modelagem
- **Pré-processamento**: tratamento de valores ausentes, codificação de variáveis categóricas e padronização quando necessário (via `ColumnTransformer`/`Pipeline`).
- **Modelo 1**: `RandomForestClassifier` com busca em grade para otimização de hiperparâmetros.
- **Modelo 2**: `LogisticRegression` (com regularização) substituindo o estimador no mesmo pipeline.
- **Validação**: validação cruzada estratificada para estimar desempenho fora da amostra.
- **Métricas**: acurácia, precisão, recall, F1, ROC-AUC e matriz de confusão.

### Estrutura do projeto
- `Titanic Survival Prediction.py`: script principal com pipeline, validação cruzada e comparação de modelos.
- `requirements.txt`: dependências do projeto.

### Como executar
1. **Pré-requisitos**: Python 3.9+ recomendado.
2. **Instalação de dependências**:
```bash
pip install -r requirements.txt
```
3. **Executar o script**:
```bash
python "Titanic Survival Prediction.py"
```

### Resultados esperados
- Relatórios de validação cruzada e métricas no conjunto de teste.
- Melhor conjunto de hiperparâmetros encontrado para cada modelo.
- Comparação clara entre Random Forest e Regressão Logística.

### Nota
Este é um projeto prático desenvolvido como parte da minha certificação de Engenharia da IA da IBM.

"""
Projeto: Titanic Survival Prediction
Descrição: Pipeline com validação cruzada e busca em grade para prever sobrevivência
           no Titanic. Dois modelos são comparados: RandomForest e Regressão Logística.
Observação: Comentários explicativos em português, separando bem as seções dos modelos.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris  # (não utilizado neste script)
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA  # (não utilizado neste script)
from sklearn.neighbors import KNeighborsClassifier  # (não utilizado neste script)
from sklearn.pipeline import Pipeline
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

## Carregamento do conjunto de dados Titanic via seaborn
titanic = sns.load_dataset('titanic')

# As duas linhas abaixo são apenas para inspeção rápida em ambientes interativos.
# Não afetam a execução do pipeline (mantidas como referência):
titanic.head()
titanic.count()

## Seleção de atributos (features) e alvo (target)
features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'class', 'who', 'adult_male', 'alone']
target = 'survived'

X = titanic[features]
y = titanic[target]

# Distribuição da classe (para observar balanceamento)
y.value_counts()

## Divisão treino/teste estratificada para manter a proporção das classes
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

## Identificação automática de colunas numéricas e categóricas
numerical_features = X_train.select_dtypes(include=['number']).columns.tolist()
categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

# Incluir colunas booleanas como categóricas (para não serem descartadas)
boolean_features = X_train.select_dtypes(include=['bool']).columns.tolist()
categorical_features = categorical_features + boolean_features

## Pré-processamento numérico: imputação por mediana + padronização
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

## Pré-processamento categórico: imputação por moda + one-hot encoding
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

## Combinação dos transformadores em um ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

############################################
# MODELO 1: RandomForestClassifier
############################################

## Pipeline: pré-processamento + classificador (Random Forest)
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])

## Espaço de busca de hiperparâmetros para Random Forest
param_grid = {
    'classifier__n_estimators': [50, 100],
    'classifier__max_depth': [None, 10, 20],
    'classifier__min_samples_split': [2, 5]
}

# Método de validação cruzada (estratificada para manter proporção das classes)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

## Busca em grade com validação cruzada
model = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring='accuracy',
    verbose=2
)

# Treinamento do modelo (ajuste dos hiperparâmetros)
model.fit(X_train, y_train)
print("Melhores hiperparâmetros (RandomForest):", model.best_params_)
print(f"Melhor média de acurácia CV (RandomForest): {model.best_score_:.2%}")

## Avaliação no conjunto de teste
y_pred = model.predict(X_test)
print("\n===== Random Forest: Relatório de Classificação =====")
print(classification_report(y_test, y_pred))

conf_matrix = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='d')

# Título e rótulos da matriz de confusão
plt.title('Titanic - RandomForest: Matriz de Confusão')
plt.xlabel('Predito')
plt.ylabel('Real')

# Exibição do gráfico
plt.tight_layout()
plt.show()

# Obter os nomes das features após o one-hot (para visualizar importâncias)
model.best_estimator_['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features)

## Importâncias das features (Random Forest)
feature_importances = model.best_estimator_['classifier'].feature_importances_

# Combinar nomes de features numéricas e categóricas codificadas
feature_names = numerical_features + list(model.best_estimator_['preprocessor']
                                        .named_transformers_['cat']
                                        .named_steps['onehot']
                                        .get_feature_names_out(categorical_features))

importance_df = pd.DataFrame({'Feature': feature_names,
                              'Importance': feature_importances
                             }).sort_values(by='Importance', ascending=False)

# Plot das importâncias de features
plt.figure(figsize=(10, 6))
plt.barh(importance_df['Feature'], importance_df['Importance'], color='skyblue')
plt.gca().invert_yaxis() 
plt.title('Most Important Features in predicting whether a passenger survived')
plt.xlabel('Importance Score')
plt.show()

# Acurácia no conjunto de teste (Random Forest)
test_score = model.score(X_test, y_test)
print(f"Test set accuracy (RandomForest): {test_score:.2%}")


############################################
# MODELO 2: LogisticRegression
############################################

### Substituir o classificador por Regressão Logística no mesmo pipeline
pipeline.set_params(classifier=LogisticRegression(random_state=42))

# Atualizar o estimador do GridSearchCV para usar o novo pipeline
model.estimator = pipeline

## Espaço de busca para Regressão Logística
param_grid = {
    # Hiperparâmetros anteriores (RF) comentados para referência
    # 'classifier__n_estimators': [50, 100],
    # 'classifier__max_depth': [None, 10, 20],
    # 'classifier__min_samples_split': [2, 5],
    'classifier__solver' : ['liblinear'],  # liblinear suporta L1 e L2
    'classifier__penalty': ['l1', 'l2'],
    'classifier__class_weight' : [None, 'balanced']
}

model.param_grid = param_grid

# Treinar novamente o GridSearchCV agora com Regressão Logística
model.fit(X_train, y_train)
print("Melhores hiperparâmetros (LogisticRegression):", model.best_params_)
print(f"Melhor média de acurácia CV (LogisticRegression): {model.best_score_:.2%}")

## Avaliação no conjunto de teste
y_pred = model.predict(X_test)

print("\n===== Regressão Logística: Relatório de Classificação =====")
print(classification_report(y_test, y_pred))

# Matriz de confusão
conf_matrix = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='d')

# Título e rótulos da matriz de confusão
plt.title('Titanic - Regressão Logística: Matriz de Confusão')
plt.xlabel('Predito')
plt.ylabel('Real')

# Exibição do gráfico
plt.tight_layout()
plt.show()

## Coeficientes da Regressão Logística (sinal indica direção do efeito)
coefficients = model.best_estimator_.named_steps['classifier'].coef_[0]

# Combinar nomes de features (numéricas + categóricas codificadas)
numerical_feature_names = numerical_features
categorical_feature_names = (model.best_estimator_.named_steps['preprocessor']
                                     .named_transformers_['cat']
                                     .named_steps['onehot']
                                     .get_feature_names_out(categorical_features)
                            )
feature_names = numerical_feature_names + list(categorical_feature_names)

# DataFrame com coeficientes (ordenado por magnitude do efeito)
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': coefficients
}).sort_values(by='Coefficient', ascending=False, key=abs)  # Sort by absolute values

# Plot das magnitudes dos coeficientes
plt.figure(figsize=(10, 6))
plt.barh(importance_df['Feature'], importance_df['Coefficient'].abs(), color='skyblue')
plt.gca().invert_yaxis()
plt.title('Feature Coefficient magnitudes for Logistic Regression model')
plt.xlabel('Coefficient Magnitude')
plt.show()

# Acurácia no conjunto de teste (Regressão Logística)
test_score = model.best_estimator_.score(X_test, y_test)
print(f"Test set accuracy (LogisticRegression): {test_score:.2%}")


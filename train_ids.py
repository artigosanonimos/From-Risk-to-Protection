import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import time

# 1) Carregar dataset preprocessado
df = pd.read_csv("NSL_KDD_preprocessed.csv")

X = df.drop(columns=["label"])
y = df["label"]

# 2) Identificar colunas numéricas e categóricas
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)

# 3) Definir os modelos supervisionados
modelos = {
    "decision_tree": DecisionTreeClassifier(
        max_depth=20,
        random_state=42
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=50,
        max_depth=15,
        n_jobs=1,
        random_state=42
    ),
}

# 4) Split 60/20/20
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)

melhor_modelo_nome = None
melhor_f1_weighted = -1.0
melhor_pipeline = None

for nome, clf in modelos.items():
    print(f"\n======= Treinando modelo: {nome} =======")

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("clf", clf)
    ])

    inicio_treino = time.time()
    pipeline.fit(X_train, y_train)
    fim_treino = time.time()
    print(f"Tempo de treino ({nome}): {fim_treino - inicio_treino:.2f} s")

    # Avaliação em validação
    y_val_pred = pipeline.predict(X_val)
    print(f"\n=== VALIDAÇÃO ({nome}) ===")
    print(classification_report(y_val, y_val_pred))
    print(confusion_matrix(y_val, y_val_pred))

    # Avaliação em teste
    y_test_pred = pipeline.predict(X_test)
    print(f"\n=== TESTE ({nome}) ===")
    print(classification_report(y_test, y_test_pred))
    print(confusion_matrix(y_test, y_test_pred))

    # Medir latência em teste (subconjunto)
    n_samples_latency = min(1000, len(X_test))
    X_test_sample = X_test.iloc[:n_samples_latency]

    start = time.time()
    _ = pipeline.predict(X_test_sample)
    end = time.time()
    latency_per_sample = (end - start) / n_samples_latency
    print(f"Latência média por amostra ({nome}): {latency_per_sample*1000:.4f} ms")

    # Pega o F1 ponderado no teste para escolher melhor
    from sklearn.metrics import f1_score
    f1_weighted = f1_score(y_test, y_test_pred, average="weighted")
    print(f"F1 ponderado no teste ({nome}): {f1_weighted:.4f}")

    if f1_weighted > melhor_f1_weighted:
        melhor_f1_weighted = f1_weighted
        melhor_modelo_nome = nome
        melhor_pipeline = pipeline

print(f"\n>>> Melhor modelo supervisionado: {melhor_modelo_nome} (F1 weighted = {melhor_f1_weighted:.4f})")

# 5) Salvar o melhor modelo (ou obrigatoriamente o Random Forest, se preferir)
joblib.dump(melhor_pipeline, "ids_iot_rf_pi.joblib")
print("Modelo salvo em ids_iot_rf_pi.joblib")

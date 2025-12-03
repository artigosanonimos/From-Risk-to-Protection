import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.pipeline import Pipeline
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

# 1) Carregar dataset preprocessado
df = pd.read_csv("NSL_KDD_preprocessed.csv")

X = df.drop(columns=["label"])
y = df["label"]

# Vamos fazer um rótulo binário: 0 = normal, 1 = ataque
y_binary = (y != "normal").astype(int)

# 2) Pré-processamento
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

# Para os métodos de cluster, é razoável usar uma amostra (pra não matar o Pi)
df_sample = df.sample(n=5000, random_state=42)
X_sample = df_sample.drop(columns=["label"])
y_sample = df_sample["label"]
y_binary_sample = (y_sample != "normal").astype(int)

print("Tamanho da amostra para clustering:", len(X_sample))

# 3) K-means (2 clusters: normal x ataque)
kmeans_pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("cluster", KMeans(n_clusters=2, random_state=42, n_init=10))
])

print("\nTreinando K-means...")
kmeans_pipeline.fit(X_sample)

# Pegar labels dos clusters
kmeans_labels = kmeans_pipeline.named_steps["cluster"].labels_

# Avaliar relação clusters x ataque/normal
ari_kmeans = adjusted_rand_score(y_binary_sample, kmeans_labels)
nmi_kmeans = normalized_mutual_info_score(y_binary_sample, kmeans_labels)
sil_kmeans = silhouette_score(
    kmeans_pipeline.named_steps["preprocess"].transform(X_sample),
    kmeans_labels
)

print("=== K-MEANS (2 clusters) ===")
print("Adjusted Rand Index (normal x ataque):", ari_kmeans)
print("Normalized Mutual Info:", nmi_kmeans)
print("Silhouette score:", sil_kmeans)

# 4) DBSCAN (para anomalias)
dbscan_pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("cluster", DBSCAN(eps=0.5, min_samples=10))
])

print("\nTreinando DBSCAN...")
dbscan_pipeline.fit(X_sample)

dbscan_labels = dbscan_pipeline.named_steps["cluster"].labels_

# DBSCAN rotula -1 como ruído (potenciais anomalias)
num_outliers = (dbscan_labels == -1).sum()
print("Total de outliers detectados (label = -1):", num_outliers)

# Só dá pra calcular silhouette se houver mais de 1 cluster distinto
unique_labels = set(dbscan_labels)
if len(unique_labels) > 1 and -1 in unique_labels and len(unique_labels) > 2:
    # exclui outliers pra silhouette
    mask = dbscan_labels != -1
    sil_dbscan = silhouette_score(
        dbscan_pipeline.named_steps["preprocess"].transform(X_sample[mask]),
        dbscan_labels[mask]
    )
    print("Silhouette score (DBSCAN, sem outliers):", sil_dbscan)
else:
    print("Silhouette do DBSCAN não pôde ser calculado (clusters insuficientes).")

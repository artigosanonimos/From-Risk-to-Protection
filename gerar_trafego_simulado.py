import pandas as pd

# Usa o dataset já preprocessado
df = pd.read_csv("NSL_KDD_preprocessed.csv")

# Amostra 2000 linhas aleatórias para simular tráfego misturado
df_sample = df.sample(n=2000, random_state=42)

# Salva mantendo a coluna 'label' (ótimo pra avaliar depois)
df_sample.to_csv("trafego_simulado.csv", index=False)

print("Arquivo trafego_simulado.csv gerado com", len(df_sample), "amostras.")

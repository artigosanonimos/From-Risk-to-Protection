import pandas as pd

# Vamos usar o arquivo oficial de treino do NSL-KDD
TRAIN_PATH = "KDDTrain+.txt"

# Colunas padrão do NSL-KDD (41 features + label + difficulty)
columns = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins",
    "logged_in","num_compromised","root_shell","su_attempted",
    "num_root","num_file_creations","num_shells","num_access_files",
    "num_outbound_cmds","is_host_login","is_guest_login","count",
    "srv_count","serror_rate","srv_serror_rate","rerror_rate",
    "srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate",
    "label","difficulty"
]

print("Lendo arquivo original:", TRAIN_PATH)
df = pd.read_csv(TRAIN_PATH, names=columns)

# Tirar a coluna 'difficulty', que não precisamos
df = df.drop(columns=["difficulty"])

print("Salvando como NSL_KDD_preprocessed.csv...")
df.to_csv("NSL_KDD_preprocessed.csv", index=False)
print("Pronto: NSL_KDD_preprocessed.csv gerado com", len(df), "linhas.")

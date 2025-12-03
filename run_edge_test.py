import pandas as pd
import joblib
import time
import psutil
import os

MODEL_PATH = "ids_iot_rf_pi.joblib"
TRAFEGO_PATH = "trafego_simulado.csv"  # ajuste o nome se precisar

def carregar_modelo():
    print(f"Carregando modelo de {MODEL_PATH}...")
    model = joblib.load(MODEL_PATH)
    return model

def ler_trafego(caminho):
    print(f"Lendo tráfego de {caminho}...")
    df = pd.read_csv(caminho)
    # Se o CSV tiver rótulo real (ex.: 'label'), você pode separá-lo:
    if "label" in df.columns:
        y_true = df["label"]
        X = df.drop(columns=["label"])
    else:
        y_true = None
        X = df
    return X, y_true

def classificar_fluxo(model, X):
    # Medir uso de CPU/memória via psutil
    process = psutil.Process(os.getpid())
    
    mem_before = process.memory_info().rss / (1024 * 1024)  # MB
    cpu_before = psutil.cpu_percent(interval=None)

    start = time.time()
    preds = model.predict(X)
    end = time.time()

    cpu_after = psutil.cpu_percent(interval=None)
    mem_after = process.memory_info().rss / (1024 * 1024)  # MB

    tempo_total = end - start
    tempo_medio = tempo_total / len(X)

    stats = {
        "tempo_total_s": tempo_total,
        "tempo_medio_ms": tempo_medio * 1000,
        "mem_before_mb": mem_before,
        "mem_after_mb": mem_after,
        "cpu_before_percent": cpu_before,
        "cpu_after_percent": cpu_after,
    }

    return preds, stats

if __name__ == "__main__":
    model = carregar_modelo()
    X, y_true = ler_trafego(TRAFEGO_PATH)

    preds, stats = classificar_fluxo(model, X)

    print(f"\nClassificadas {len(X)} amostras.")
    print(f"Tempo total: {stats['tempo_total_s']:.4f} s")
    print(f"Tempo médio por amostra: {stats['tempo_medio_ms']:.4f} ms")
    print(f"Mem antes/depois: {stats['mem_before_mb']:.2f} MB -> {stats['mem_after_mb']:.2f} MB")
    print(f"CPU antes/depois: {stats['cpu_before_percent']:.1f}% -> {stats['cpu_after_percent']:.1f}%")

    # Resumo de normal vs ataque (assumindo rótulo 'normal' para tráfego benigno)
    normais = (preds == "normal").sum()
    ataques = len(preds) - normais
    print(f"Normais previstos: {normais}")
    print(f"Ataques previstos: {ataques}")

    # Se tiver rótulos verdadeiros, dá pra medir acurácia de forma simples:
    if y_true is not None:
        from sklearn.metrics import classification_report, confusion_matrix
        print("\n=== AVALIAÇÃO NO PI (USANDO RÓTULOS REAIS) ===")
        print(classification_report(y_true, preds))
        print(confusion_matrix(y_true, preds))

#!/usr/bin/env python3

import glob
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PASTA_DATASETS = Path("datasets_csi")
PASTA_LOGS = Path("logs_isac")
PASTA_SAIDA = Path("resultados_wp2")
PASTA_SAIDA.mkdir(exist_ok=True)


def parse_icmp_logs():
    registros = []
    for arq in sorted(PASTA_LOGS.glob("icmp_ISAC_*.txt")):
        txt = arq.read_text(encoding="utf-8", errors="ignore")
        m_freq = re.search(r"Freq:\s*([\d.]+)\s*Hz", txt)
        if not m_freq:
            continue
        freq = int(round(float(m_freq.group(1))))

        blocos = re.split(r"\n(?=\[)", txt)
        pdrs, rtt_avgs, rtt_maxs, jitters, tx_tot, rx_tot = [], [], [], [], 0, 0

        for b in blocos:
            m_pkt = re.search(
                r"(\d+)\s+packets transmitted,\s+(\d+)\s+received,\s+([\d.]+)%\s+packet loss", b
            )
            m_rtt = re.search(
                r"rtt min/avg/max/mdev = ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)\s*ms", b
            )
            if m_pkt:
                tx, rx = int(m_pkt.group(1)), int(m_pkt.group(2))
                tx_tot += tx
                rx_tot += rx
                pdrs.append(100.0 * rx / tx if tx > 0 else 0.0)
            if m_rtt:
                rtt_avgs.append(float(m_rtt.group(2)))
                rtt_maxs.append(float(m_rtt.group(3)))
                jitters.append(float(m_rtt.group(4)))

        registros.append({
            "freq_hz": freq,
            "icmp_tx_total": tx_tot,
            "icmp_rx_total": rx_tot,
            "pdr_icmp_pct": float(np.mean(pdrs)) if pdrs else np.nan,
            "pdr_icmp_min_pct": float(np.min(pdrs)) if pdrs else np.nan,
            "rtt_avg_ms": float(np.mean(rtt_avgs)) if rtt_avgs else np.nan,
            "rtt_max_ms": float(np.max(rtt_maxs)) if rtt_maxs else np.nan,
            "jitter_ms": float(np.mean(jitters)) if jitters else np.nan,
        })
    return pd.DataFrame(registros)


def parse_sys_logs():
    registros = []
    for arq in sorted(PASTA_LOGS.glob("sys_ISAC_*.csv")):
        df = pd.read_csv(arq)
        if df.empty:
            continue
        freq = int(round(float(df["freq_hz"].iloc[0])))
        registros.append({
            "freq_hz": freq,
            "rx_kbps_mean": df["rx_kbps"].mean(),
            "tx_kbps_mean": df["tx_kbps"].mean(),
            "total_kbps_mean": df["total_kbps"].mean(),
            "total_kbps_std": df["total_kbps"].std(),
            "cpu_mean_pct": df["cpu_pct"].mean(),
            "cpu_max_pct": df["cpu_pct"].max(),
            "ram_mean_pct": df["ram_pct"].mean(),
        })
    return pd.DataFrame(registros)


def calcular_pdr_mqtt_no(pkt_ids):
    """Calcula PDR MQTT usando a sequencia de pkt_id (incremento padrao = 10)."""
    ids = np.asarray(pkt_ids, dtype=np.int64)
    if len(ids) < 2:
        return 100.0, len(ids), len(ids)

    diffs = np.diff(ids)
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return 100.0, len(ids), len(ids)

    passo = int(np.median(pos))
    if passo <= 0:
        passo = 10

    # Trata eventual reinicio de contador no meio da coleta (diff <= 0)
    esperados = 1
    for d in diffs:
        if d > 0:
            esperados += max(1, int(round(d / passo)))
        else:
            esperados += 1

    recebidos = len(ids)
    pdr = min(100.0, 100.0 * recebidos / esperados)
    return pdr, recebidos, esperados


def parse_mqtt_isac():
    registros = []
    for arq in sorted(PASTA_DATASETS.glob("csi_*ISAC*.csv")):
        df = pd.read_csv(arq, usecols=["timestamp_rpi_ms", "node_id", "freq_hz", "pkt_id", "rssi"])
        if df.empty:
            continue
        freq = int(round(float(df["freq_hz"].iloc[0])))
        duracao_s = max((df["timestamp_rpi_ms"].max() - df["timestamp_rpi_ms"].min()) / 1000.0, 1.0)

        pdrs_no, rec_tot, esp_tot, dt_jits = [], 0, 0, []
        for _, g in df.sort_values("timestamp_rpi_ms").groupby("node_id"):
            pdr_n, rec_n, esp_n = calcular_pdr_mqtt_no(g["pkt_id"].values)
            pdrs_no.append(pdr_n)
            rec_tot += rec_n
            esp_tot += esp_n
            dt = np.diff(g["timestamp_rpi_ms"].values)
            if len(dt) > 1:
                dt_jits.append(np.std(dt))

        registros.append({
            "freq_hz": freq,
            "mqtt_msgs_rx": rec_tot,
            "mqtt_msgs_esp": esp_tot,
            "pdr_mqtt_pct": 100.0 * rec_tot / esp_tot if esp_tot > 0 else np.nan,
            "mqtt_rate_msg_s": rec_tot / duracao_s,
            "mqtt_iat_std_ms": float(np.mean(dt_jits)) if dt_jits else np.nan,
            "rssi_medio_dbm": df["rssi"].mean(),
        })
    return pd.DataFrame(registros)


def plotar_graficos(df):
    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 300,
    })

    freqs = df["freq_hz"].values
    x = np.arange(len(freqs))
    labels = [f"{f} Hz" for f in freqs]

    # Figura 1: PDR (ICMP vs MQTT) e Latencia/Jitter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    w = 0.34
    b1 = ax1.bar(x - w/2, df["pdr_icmp_pct"], width=w, label="PDR ICMP (Rede)", color="#1f77b4")
    b2 = ax1.bar(x + w/2, df["pdr_mqtt_pct"], width=w, label="PDR MQTT (Aplicação)", color="#2ca02c")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(95, 100.8)
    ax1.set_ylabel("Taxa de Entrega - PDR (%)")
    ax1.set_xlabel("Taxa de Amostragem ISAC ($f_s$)")
    ax1.set_title("(a) Confiabilidade (PDR) - Rede vs. MQTT")
    ax1.legend(loc="lower left")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width()/2, h),
                         ha="center", va="bottom", fontsize=8, xytext=(0, 2),
                         textcoords="offset points")

    ax2.errorbar(freqs, df["rtt_avg_ms"], yerr=df["jitter_ms"], fmt="-o",
                 capsize=5, linewidth=2, color="#d62728", label="Latência Média ± Jitter (mdev)")
    ax2.plot(freqs, df["rtt_max_ms"], "--s", linewidth=1.3, color="#ff7f0e",
             alpha=0.85, label="Latência Máxima (Pico)")
    ax2.axhline(200, color="gray", linestyle=":", linewidth=1.4, label="Meta Operacional (200 ms)")
    ax2.set_xticks(freqs)
    ax2.set_xlabel("Taxa de Amostragem ISAC ($f_s$, Hz)")
    ax2.set_ylabel("Latência / Jitter (ms)")
    ax2.set_title("(b) Latência Fim-a-Fim (RTT) e Jitter")
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(PASTA_SAIDA / "wp2_pdr_latencia_jitter.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figura 2: Vazao (kbps) e CPU/RAM
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.bar(x, df["rx_kbps_mean"], width=0.5, label="RX wlan0 (MQTT ESP32 → RPi)", color="#1f77b4")
    ax1.bar(x, df["tx_kbps_mean"], width=0.5, bottom=df["rx_kbps_mean"],
            label="TX wlan0 (Estímulo ISAC RPi → ESP32)", color="#aec7e8")
    for i, tot in enumerate(df["total_kbps_mean"]):
        ax1.annotate(f"{tot:.1f} kbps", (x[i], tot), ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold", xytext=(0, 3), textcoords="offset points")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Vazão Média na Interface wlan0 (kbps)")
    ax1.set_xlabel("Taxa de Amostragem ISAC ($f_s$)")
    ax1.set_title("(a) Consumo de Largura de Banda no Access Point")
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.plot(freqs, df["cpu_mean_pct"], "-o", linewidth=2, color="#9467bd", label="CPU Média (%)")
    ax2.plot(freqs, df["cpu_max_pct"], "--^", linewidth=1.4, color="#c5b0d5", label="CPU Pico (%)")
    ax2.plot(freqs, df["ram_mean_pct"], "-s", linewidth=2, color="#2ca02c", label="RAM Média (%)")
    ax2.set_xticks(freqs)
    ax2.set_ylim(0, max(15.0, df["cpu_max_pct"].max() * 1.25))
    ax2.set_xlabel("Taxa de Amostragem ISAC ($f_s$, Hz)")
    ax2.set_ylabel("Utilização de Recursos na RPi 5 (%)")
    ax2.set_title("(b) Overhead Computacional na Borda (RPi 5)")
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(PASTA_SAIDA / "wp2_vazao_cpu_ram.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    df_icmp = parse_icmp_logs()
    df_sys = parse_sys_logs()
    df_mqtt = parse_mqtt_isac()

    df = df_icmp.merge(df_mqtt, on="freq_hz", how="outer").merge(df_sys, on="freq_hz", how="outer")
    df = df.sort_values("freq_hz").reset_index(drop=True)

    csv_out = PASTA_SAIDA / "tabela_wp2_consolidada.csv"
    df.to_csv(csv_out, index=False, float_format="%.3f")

    cols_resumo = [
        "freq_hz", "pdr_icmp_pct", "pdr_mqtt_pct", "rtt_avg_ms", "jitter_ms",
        "rtt_max_ms", "total_kbps_mean", "cpu_mean_pct", "ram_mean_pct", "mqtt_msgs_rx"
    ]
    print("\n=== TABELA CONSOLIDADA WP2 (COEXISTÊNCIA ISAC) ===")
    print(df[cols_resumo].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    plotar_graficos(df)
    print(f"\nArquivos salvos em: {PASTA_SAIDA.resolve()}/")


if __name__ == "__main__":
    main()
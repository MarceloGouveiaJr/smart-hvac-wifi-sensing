#!/usr/bin/env python3

import argparse
import csv
import os
import signal
import subprocess
import threading
import time
from datetime import datetime

def descobrir_ips_esp32():
    ssh_ip = os.environ.get("SSH_CLIENT", "").split()[0] if os.environ.get("SSH_CLIENT") else None
    out = subprocess.check_output(["ip", "neigh", "show", "dev", "wlan0"], text=True)
    ips = []
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0].startswith("10.42.0.") and "FAILED" not in line:
            if parts[0] != ssh_ip:
                ips.append(parts[0])
    return sorted(set(ips))

def ler_bytes_wlan0():
    with open("/sys/class/net/wlan0/statistics/rx_bytes") as f:
        rx = int(f.read().strip())
    with open("/sys/class/net/wlan0/statistics/tx_bytes") as f:
        tx = int(f.read().strip())
    return rx, tx

def ler_cpu_stat():
    with open("/proc/stat") as f:
        parts = [int(x) for x in f.readline().split()[1:]]
    idle = parts[3] + parts[4]
    total = sum(parts)
    return idle, total

def ler_ram_pct():
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            mem[k] = int(v.strip().split()[0])
    return 100.0 * (1.0 - mem["MemAvailable"] / mem["MemTotal"])

def monitorar_sistema(stop_event, caminho_csv, freq):
    rx_ant, tx_ant = ler_bytes_wlan0()
    idle_ant, total_ant = ler_cpu_stat()
    t_ant = time.time()

    with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_ms", "freq_hz", "rx_kbps", "tx_kbps", "total_kbps", "cpu_pct", "ram_pct"])
        while not stop_event.wait(1.0):
            t_agora = time.time()
            dt = max(t_agora - t_ant, 1e-6)
            rx_ag, tx_ag = ler_bytes_wlan0()
            idle_ag, total_ag = ler_cpu_stat()

            rx_kbps = ((rx_ag - rx_ant) * 8.0) / (dt * 1000.0)
            tx_kbps = ((tx_ag - tx_ant) * 8.0) / (dt * 1000.0)
            d_total = max(total_ag - total_ant, 1)
            cpu_pct = 100.0 * (1.0 - (idle_ag - idle_ant) / d_total)
            ram_pct = ler_ram_pct()

            w.writerow([
                int(t_agora * 1000), freq,
                round(rx_kbps, 2), round(tx_kbps, 2), round(rx_kbps + tx_kbps, 2),
                round(cpu_pct, 2), round(ram_pct, 2)
            ])
            f.flush()
            rx_ant, tx_ant, idle_ant, total_ant, t_ant = rx_ag, tx_ag, idle_ag, total_ag, t_agora

def main():
    parser = argparse.ArgumentParser(description="Gerador ISAC (ICMP) + Monitor de Rede/CPU/RAM")
    parser.add_argument("--freq", type=float, default=10.0, help="Frequência em Hz (5, 10, 25, 50)")
    parser.add_argument("--duracao", type=int, default=0, help="Duração em segundos (0 = até Ctrl+C)")
    parser.add_argument("--ips", nargs="*", help="IPs manuais (opcional)")
    parser.add_argument("--tag", type=str, default="ensaio", help="Rótulo do log (ex: ISAC_25Hz, EMPTY)")
    args = parser.parse_args()

    ips = args.ips if args.ips else descobrir_ips_esp32()
    if not ips:
        print("Nenhum ESP32 detectado em wlan0. Verifique a alimentação ou informe com --ips.")
        return

    os.makedirs("logs_isac", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_sys = f"logs_isac/sys_{args.tag}_{int(args.freq)}Hz_{ts}.csv"
    txt_icmp = f"logs_isac/icmp_{args.tag}_{int(args.freq)}Hz_{ts}.txt"

    intervalo = 1.0 / args.freq
    print(f"Estímulo ISAC: {args.freq} Hz -> Alvos: {ips}")
    print(f"Logs salvos em: {csv_sys} e {txt_icmp}\n")

    stop_event = threading.Event()
    t_mon = threading.Thread(target=monitorar_sistema, args=(stop_event, csv_sys, args.freq), daemon=True)
    t_mon.start()

    processos = []
    saidas = {}
    threads = []

    def coletar_saida(ip_alvo, proc):
        out, _ = proc.communicate()
        saidas[ip_alvo] = out

    for ip in ips:
        cmd = ["ping", "-q", "-i", f"{intervalo:.4f}", ip]
        if args.duracao > 0:
            cmd = ["ping", "-q", "-i", f"{intervalo:.4f}", "-w", str(args.duracao), ip]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        processos.append((ip, p))
        t = threading.Thread(target=coletar_saida, args=(ip, p), daemon=True)
        t.start()
        threads.append(t)

    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nEncerrando gerador ISAC...")
        for _, p in processos:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for t in threads:
            t.join(timeout=3.0)
    finally:
        stop_event.set()
        t_mon.join(timeout=2.0)

    print("\n--- Resumo ICMP ---")
    with open(txt_icmp, "w", encoding="utf-8") as f_out:
        f_out.write(f"Freq: {args.freq} Hz | Duracao: {args.duracao}s | Alvos: {ips}\n\n")
        for ip, _ in processos:
            saida = saidas.get(ip, "")
            print(f"[{ip}]")
            f_out.write(f"[{ip}]\n")
            for l in saida.splitlines():
                if "packets transmitted" in l or "rtt" in l:
                    print(f"  {l}")
                    f_out.write(f"  {l}\n")

if __name__ == "__main__":
    main()
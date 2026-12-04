#!/usr/bin/env python3

import argparse
import csv
import json
import os
import time
from datetime import datetime
import paho.mqtt.client as mqtt

BROKER = "127.0.0.1"
PORTA = 1883
TOPICO = "cnpem/aro/csi/#"

contadores = {"node_1": 0, "node_2": 0, "node_3": 0, "outros": 0}
ultimo_status = time.time()

def criar_cliente_mqtt():
    # Compatível tanto com paho-mqtt v1.x quanto v2.x
    if hasattr(mqtt, "CallbackAPIVersion"):
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
    return mqtt.Client()

def main():
    parser = argparse.ArgumentParser(description="Coletor CSI MQTT -> CSV")
    parser.add_argument("--classe", type=int, required=True, choices=[0, 1, 2],
                        help="0=EMPTY, 1=STATIC_WORK, 2=DYNAMIC_ACTIVE")
    parser.add_argument("--nome", type=str, required=True,
                        help="Rótulo textual (ex: EMPTY, STATIC_WORK, DYNAMIC_ACTIVE)")
    parser.add_argument("--freq", type=int, default=10,
                        help="Frequência ISAC usada no ensaio (Hz) para registro no nome do arquivo")
    parser.add_argument("--duracao", type=int, default=300,
                        help="Duração da gravação em segundos (ex: 300 = 5 min; 0 = manual)")
    parser.add_argument("--pasta", type=str, default="datasets_csi",
                        help="Pasta de destino dos CSVs")
    args = parser.parse_args()

    os.makedirs(args.pasta, exist_ok=True)
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    caminho_csv = os.path.join(
        args.pasta,
        f"csi_c{args.classe}_{args.nome}_{args.freq}Hz_{ts_str}.csv"
    )

    arquivo = open(caminho_csv, mode="w", newline="", encoding="utf-8")
    writer = csv.writer(arquivo)
    writer.writerow([
        "timestamp_rpi_ms", "node_id", "classe", "classe_nome",
        "freq_hz", "pkt_id", "mac", "rssi", "csi_len", "csi_raw"
    ])

    inicio = time.time()

    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print(f"[MQTT] Conectado ao broker. Assinando {TOPICO}...")
            client.subscribe(TOPICO)
        else:
            print(f"[MQTT] Falha na conexão. Código: {rc}")

    def on_message(client, userdata, msg):
        global ultimo_status
        agora_ms = int(time.time() * 1000)
        node_id = msg.topic.split("/")[-1]
        try:
            dados = json.loads(msg.payload.decode("utf-8"))
        except Exception as e:
            print(f"[AVISO] JSON inválido de {node_id}: {e}")
            return

        writer.writerow([
            agora_ms,
            node_id,
            args.classe,
            args.nome,
            args.freq,
            dados.get("id", -1),
            dados.get("mac", ""),
            dados.get("rssi", 0),
            dados.get("len", 0),
            json.dumps(dados.get("csi", []))
        ])

        if node_id in contadores:
            contadores[node_id] += 1
        else:
            contadores["outros"] += 1

        if time.time() - ultimo_status >= 2.0:
            arquivo.flush()
            decorrido = int(time.time() - inicio)
            print(f"[{decorrido:4d}s] Recebidos -> node_1: {contadores['node_1']} | "
                  f"node_2: {contadores['node_2']} | node_3: {contadores['node_3']}")
            ultimo_status = time.time()

    client = criar_cliente_mqtt()
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(BROKER, PORTA, 60)
    client.loop_start()

    print(f"Gravando em: {caminho_csv}")
    print(f"Classe: {args.classe} ({args.nome}) | Duração: {args.duracao}s (Ctrl+C para parar)\n")

    try:
        while True:
            time.sleep(0.5)
            if args.duracao > 0 and (time.time() - inicio) >= args.duracao:
                print("\nTempo de coleta atingido!")
                break
    except KeyboardInterrupt:
        print("\nColeta interrompida manualmente.")
    finally:
        client.loop_stop()
        client.disconnect()
        arquivo.flush()
        arquivo.close()
        total = sum(contadores.values())
        print(f"Arquivo salvo com {total} amostras: {caminho_csv}")

if __name__ == "__main__":
    main()
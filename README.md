# Smart HVAC & Lighting via WiFi Sensing (ISAC + CSI)

[![Unicamp FEEC](https://img.shields.io/badge/FEEC-Unicamp-cc0000?style=flat-square)](https://www.fee.unicamp.br/)
[![ESP-IDF](https://img.shields.io/badge/ESP32-ESP--IDF%20%2F%20FreeRTOS-00979D?style=flat-square)](https://docs.espressif.com/projects/esp-idf/)
[![Raspberry Pi 5](https://img.shields.io/badge/Edge-Raspberry%20Pi%205-C51A4A?style=flat-square)](https://www.raspberrypi.com/)
[![Python](https://img.shields.io/badge/Python-3.10%2B%20%7C%20scikit--learn-3776AB?style=flat-square)](https://www.python.org/)
[![MQTT](https://img.shields.io/badge/Protocol-IEEE%20802.11n%20%2B%20MQTT-660066?style=flat-square)](https://mqtt.org/)

> **Arquitetura Edge-IoT Baseada no Paradigma ISAC e Máquina de Estados com Histerese para Automação Não-Invasiva de Iluminação e Climatização no Laboratório ARO/CNPEM via WiFi Sensing (CSI)**

Projeto experimental desenvolvido na disciplina **P_IA366H (Conectividade em IoT)** da Faculdade de Engenharia Elétrica e de Computação (**FEEC/Unicamp**) e implantado em ambiente real no Laboratório do Grupo de Automação e Robótica (**ARO/DAT — CNPEM**, Campinas/SP).

- **Artigo completo (IEEE 5 páginas):** [`Artigo_Marcelo_Gouveia.pdf`](artigo/Artigo_Marcelo_Gouveia.pdf)

---

## 1. Visão Geral do Projeto

Sistemas tradicionais de presença (como sensores PIR) falham frequentemente diante de ocupantes estáticos em bancadas e não estimam o nível de atividade metabólica para controle antecipativo (*feed-forward*) de climatização (HVAC), enquanto soluções baseadas em visão computacional impõem restrições de privacidade (LGPD) e alto custo de banda/hardware.

Este repositório implementa e valida uma arquitetura **Edge-IoT de baixo custo** fundamentada no paradigma **ISAC (*Integrated Sensing and Communication*)**, utilizando uma rede Wi-Fi padrão IEEE 802.11n (AP-STA + TCP/IP + MQTT) simultaneamente para comunicação de telemetria e sensoriamento *device-free* baseado em **CSI (*Channel State Information*)** de $52$ subportadoras OFDM.

### Principais Contribuições
1. **Coexistência ISAC sobre pilha padrão IP/MQTT:** validação experimental de $5\text{ Hz}$ a $50\text{ Hz}$ sem protocolos proprietários isolados (como ESP-NOW).
2. **Diversidade Espacial Multi-Estática ($1\text{ Tx} / 3\text{ Rx}$):** fusão sincronizada de três receptores ESP32 distribuídos em um laboratório real de $70\text{ m}^2$ em regime NLOS.
3. **Mitigação de *Domain Shift* com Auto-Calibração Diária ($30\text{ s}$):** compressão de $318$ atributos espectrais brutos para $36$ escalares dinâmicos invariantes à posição ($12$ por nó), validada em tempo real no processador da Raspberry Pi 5.
4. **Controle Estável via Máquina de Estados Finitos (FSM):** filtragem com histerese temporal em quatro estados ($S_0$ a $S_3$) para proteção de compressores HVAC e eliminação de apagões indevidos.

---

## 2. Arquitetura e Implantação Física

A topologia multi-estática é composta por um nó central *High-End* e três nós sensores *Middle/Low-End*:

- **Gateway Edge / Transmissor (Tx):** Raspberry Pi 5 Model B (Quad-Core ARM Cortex-A76, $8\text{ GB}$ RAM) operando como Access Point Wi-Fi $2{,}4\text{ GHz}$ (`hostapd`/`dnsmasq`), broker MQTT (*Eclipse Mosquitto*), gerador de estímulo ISAC (ICMP unicast), classificador de aprendizado de máquina e controlador FSM.
- **Nós Receptores CSI (Rx1–Rx3):** $3\times$ ESP32 DevKit rodando firmware em C (ESP-IDF/FreeRTOS), capturando o CSI via *callback* `wifi_csi_rx_cb()` e publicando `pkt_id`, RSSI e vetor CSI bruto em JSON no tópico `cnpem/aro/csi/node_X` (QoS 0).

| Dispositivo | Papel na Topologia | Posicionamento no Laboratório ARO/CNPEM |
| :--- | :--- | :--- |
| **Raspberry Pi 5** | Gateway Edge / AP (Tx) | Interseção das paredes noroeste e nordeste |
| **ESP32 `node_1`** | Receptor CSI (Rx1) | Parede chanfrada sudeste, acima dos armários metálicos laranja |
| **ESP32 `node_2`** | Receptor CSI (Rx2) | Pilar azul junto à fachada envidraçada |
| **ESP32 `node_3`** | Receptor CSI (Rx3) | Acima da bancada com fontes, próximo à Raspberry Pi 5 |

---

## 3. Principais Resultados Experimentais

Os experimentos foram conduzidos sobre **$31.173$ amostras CSI** coletadas a $50\text{ Hz}$ em $7$ sessões ao longo de dois dias, contemplando três classes: `EMPTY` ($9.607$ amostras), `STATIC_WORK` ($12.682$ amostras) e `DYNAMIC_ACTIVE` ($8.884$ amostras).

### 3.1. Coexistência ISAC — Rede e Recursos na Borda (Raspberry Pi 5)

| Taxa ($f_s$) | PDR ICMP | PDR MQTT | RTT Médio | Jitter | Vazão AP (`wlan0`) | CPU RPi 5 | RAM RPi 5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $5\text{ Hz}$ | $99{,}71\%$ | $100{,}00\%$ | $5{,}87\text{ ms}$ | $11{,}98\text{ ms}$ | $34{,}88\text{ kbps}$ | $0{,}15\%$ | $4{,}97\%$ |
| $10\text{ Hz}$ | $100{,}00\%$ | $100{,}00\%$ | $5{,}09\text{ ms}$ | $3{,}26\text{ ms}$ | $69{,}35\text{ kbps}$ | $0{,}17\%$ | $4{,}95\%$ |
| $25\text{ Hz}$ | $100{,}00\%$ | $100{,}00\%$ | $3{,}69\text{ ms}$ | $3{,}21\text{ ms}$ | $171{,}54\text{ kbps}$ | $0{,}24\%$ | $4{,}97\%$ |
| **$50\text{ Hz}$** | **$100{,}00\%$** | **$100{,}00\%$** | **$3{,}02\text{ ms}$** | **$2{,}75\text{ ms}$** | **$339{,}11\text{ kbps}$** | **$1{,}25\%$** | **$5{,}02\%$** |

### 3.2. Ganho Espacial, Ablação de Generalização e Inferência Real na RPi 5

- **Ganho espacial multi-estático (CV-5, Random Forest bruto):** fusão dos $3$ nós atingiu **$97{,}00\% \pm 2{,}41\%$** ($F_1 = 0{,}967$), superando em **$+10{,}17\text{ p.p.}$** o pior enlace isolado (`node_2`: $86{,}83\%$).
- **Superação do *Domain Shift* ($5.904$ janelas em $12$ combinações inter-sessão inéditas):**

| Configuração / Modelo | Atributos | CV-5 | Inter-Sessão ($12\times$) | Inter-Dias | Inferência RPi 5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `X_full` (Bruto, $3$ nós) — RF | $318$ | **$97{,}00\%$** | $19{,}46\%$ ($F_1 = 0{,}19$) | $62{,}52\%$ | — |
| `X_dyn` (Dinâmico Bruto, $3$ nós) — RF | $492$ | $86{,}85\%$ | $31{,}28\%$ ($F_1 = 0{,}30$) | $61{,}93\%$ | — |
| `X_cal` (Calibrado $30\text{ s}$, $3$ nós) — RF | $489$ | $95{,}35\%$ | $66{,}93\%$ ($F_1 = 0{,}61$) | **$100{,}00\%$** | — |
| **Compacto Calibrado ($3$ nós) — RF** | **$36$** | $92{,}67\%$ | **$82{,}25\%$ ($F_1 = 0{,}80$)** | **$100{,}00\%$** | **$5{,}28\text{ ms}$** |
| Compacto Calibrado ($3$ nós) — SVM (RBF) | $36$ | $92{,}85\%$ | $73{,}96\%$ ($F_1 = 0{,}72$) | $100{,}00\%$ | **$0{,}18\text{ ms}$** |
| Compacto Calibrado ($3$ nós) — MLP ($32$-$16$) | $36$ | $92{,}43\%$ | $72{,}91\%$ ($F_1 = 0{,}71$) | $100{,}00\%$ | **$0{,}14\text{ ms}$** |
| Compacto Calibrado ($2$ nós Alta SNR) — RF | $24$ | $90{,}25\%$ | $75{,}36\%$ ($F_1 = 0{,}74$) | $100{,}00\%$ | $5{,}40\text{ ms}$ |

- **Detecção binária de presença (`EMPTY` vs. Ocupado):** **$99{,}51\%$** nas $5.904$ janelas inéditas, com falso negativo crítico (`STATIC_WORK` $\to$ `EMPTY`) de apenas **$0{,}87\%$** ($\approx 43\times$ menor que os $37{,}37\%$ reportados na literatura de referência).
- **Latência fim-a-fim total ($50\text{ Hz}$):** $3{,}02\text{ ms}$ (rede) $+$ $5{,}28\text{ ms}$ (inferência RF na RPi 5) $=$ **$8{,}30\text{ ms}$** ($\approx 24\times$ abaixo da meta operacional de $200\text{ ms}$).

### 3.3. Máquina de Estados com Histerese (Ensaio Contínuo de $18\text{ min}$)

Estados implementados: **$S_0$ (Standby: OFF / $26\,^\circ\text{C}$)**, **$S_1$ (Padrão: ON / $23\,^\circ\text{C}$)**, **$S_2$ (Intensa / *Feed-Forward*: ON / $21\,^\circ\text{C}$)** e **$S_3$ (Histerese: ON / $24\,^\circ\text{C}$, $T_{\text{off}} = 5\text{ min}$)**.

| Métrica de Estabilidade ($720$ janelas inéditas) | Acionamento Direto (ML Bruto) | Filtrado pela FSM | Redução |
| :--- | :---: | :---: | :---: |
| Chaveamentos de Iluminação (ON/OFF) | $4$ | **$2$** | **$-50{,}0\%$** |
| Trocas de Setpoint de HVAC | $45$ | **$6$** | **$-86{,}7\%$** |
| Apagões Indevidos com Ocupante Presente | $0$ | **$0$** | $0$ erros |

---

## 4. Estrutura do Repositório

```text
smart-hvac-wifi-sensing/
├── artigo/
│   └── Artigo_Marcelo_Gouveia.pdf     # Artigo final no formato IEEE (5 páginas)
├── esp32_firmware/                    # Firmware ESP-IDF (C / FreeRTOS) para extração de CSI e publicação MQTT
│   ├── CMakeLists.txt
│   └── main/
│       └── app_main.c                 # Callback wifi_csi_rx_cb(), decimação controlada e cliente MQTT
├── rpi_edge/                          # Scripts executados no gateway Raspberry Pi 5
│   └── gerador_isac.py                # Estímulo ICMP unicast (5 a 50 Hz) + auditoria de rede
├── data_analysis/                     # Scripts de coleta sincronizada via MQTT e análise exploratória
├── dados/                             # Scripts de validação experimental, logs e resultados
│   ├── logs_isac/                     # Logs de coexistência ISAC (ICMP, CPU, RAM e vazão wlan0)
│   └── ...                            # Scripts de ablação, auto-calibração, treinamento e simulação da FSM
└── README.md
```

---

## 5. Como Reproduzir

### 5.1. Firmware dos Nós Sensores (ESP32 — ESP-IDF)
1. Instale o [ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/get-started/) (v5.x).
2. Edite `esp32_firmware/main/app_main.c` configurando as credenciais da sua rede Wi-Fi local, o endereço IP do broker MQTT e o identificador do nó (`node_1`, `node_2` ou `node_3`):
   ```c
   #define WIFI_SSID "SEU_SSID_AQUI"
   #define WIFI_PASS "SUA_SENHA_AQUI"
   ```
3. Compile e grave em cada ESP32:
   ```bash
   cd esp32_firmware
   idf.py set-target esp32
   idf.py build flash monitor
   ```

### 5.2. Gateway Edge e Coexistência ISAC (Raspberry Pi 5)
1. Configure o Access Point $2{,}4\text{ GHz}$ (`hostapd`/`dnsmasq`) e o broker MQTT (`mosquitto`).
2. Execute o gerador de estímulo ISAC especificando a frequência desejada ($5$, $10$, $25$ ou $50\text{ Hz}$):
   ```bash
   python3 rpi_edge/gerador_isac.py
   python3 data_analysis/coletor_csi.py --classe 0 --nome EMPTY --freq 50 --duracao 300
   python3 rpi_edge/gerador_isac.py --freq 50 --duracao 310 --tag EMPTY
   ```

### 5.3. Treinamento, Ablação de Generalização e Simulação da FSM (Python)
Instale as dependências:
```bash
pip install numpy pandas scikit-learn matplotlib joblib paho-mqtt
```
Na pasta `dados/`, execute os pipelines experimentais:
```bash
# Avaliação de ablação, auto-calibração diária (30 s) e benchmark de inferência
python3 otimizacao_wp4_final.py

# Validação temporal da Máquina de Estados com Histerese (18 min em sessões inéditas)
python3 simulacao_wp5_fsm.py
```
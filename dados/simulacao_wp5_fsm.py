#!/usr/bin/env python3

import json
import re
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import RandomForestClassifier

PASTA_DATASETS = Path("datasets_csi")
PASTA_SAIDA = Path("resultados_wp5")
PASTA_SAIDA.mkdir(exist_ok=True)

CLASSES_VALIDAS = {"EMPTY": 0, "STATIC_WORK": 1, "DYNAMIC_ACTIVE": 2}
NOS = ["node_1", "node_2", "node_3"]
WINDOW_SEC, STRIDE_SEC, MIN_PKTS, CALIB_SEC = 3.0, 1.5, 5, 30.0

# Sessoes reservadas exclusivamente para o replay de teste (100% fora do treino)
SESSOES_TESTE = {
    0: "csi_c0_EMPTY_50Hz_20261123_074358.csv",
    1: "csi_c1_STATIC_WORK_50Hz_20261123_092739.csv",
    2: "csi_c2_DYNAMIC_ACTIVE_50Hz_20261123_131503.csv",
}


def extrair_52_amplitudes(csi_raw_str):
    arr = np.asarray(json.loads(csi_raw_str), dtype=np.float32)
    if len(arr) < 128:
        return None
    pares = arr.reshape(-1, 2)
    mags = np.hypot(pares[:, 0], pares[:, 1])
    amp52 = np.concatenate([mags[65:91], mags[102:128]]) if len(arr) >= 256 else np.concatenate([mags[2:28], mags[38:64]])
    norma = np.linalg.norm(amp52)
    return amp52 / norma if norma >= 1e-6 else None


def filtrar_outliers_mad(mat, limiar=3.5):
    if len(mat) < 4:
        return mat
    med = np.median(mat, axis=0)
    mad = np.median(np.abs(mat - med), axis=0) + 1e-6
    z = 0.6745 * np.abs(mat - med) / mad
    return np.where(z > limiar, med, mat)


def carregar_janelas_compactas():
    brutas = []
    for arq in sorted(PASTA_DATASETS.glob("csi_c*.csv")):
        if any(tag in arq.name.upper() for tag in ("ISAC", "ROTINA", "TESTE")):
            continue
        df = pd.read_csv(arq)
        if df.empty:
            continue
        cls_nome = str(df["classe_nome"].iloc[0]).strip().upper()
        if cls_nome not in CLASSES_VALIDAS:
            continue
        cid = CLASSES_VALIDAS[cls_nome]
        m = re.search(r"_(20\d{6})_", arq.name)
        dia = m.group(1) if m else "desconhecido"

        amps = [extrair_52_amplitudes(s) for s in df["csi_raw"]]
        mask = [a is not None for a in amps]
        df = df.loc[mask].reset_index(drop=True)
        amps_mat = np.vstack([a for a in amps if a is not None])

        t_ms = df["timestamp_rpi_ms"].values
        rssis = df["rssi"].values.astype(np.float32)
        idx_no = {no: np.where(df["node_id"].values == no)[0] for no in NOS}

        t_ini, t_fim = t_ms.min(), t_ms.max()
        t = t_ini
        win_ms, stride_ms = int(WINDOW_SEC * 1000), int(STRIDE_SEC * 1000)

        while t + win_ms <= t_fim:
            info_nos = {}
            ok = True
            for no in NOS:
                idxs = idx_no[no]
                sel = idxs[(t_ms[idxs] >= t) & (t_ms[idxs] < t + win_ms)]
                if len(sel) < MIN_PKTS:
                    ok = False
                    break
                mat = filtrar_outliers_mad(amps_mat[sel])
                info_nos[no] = {
                    "mean52": mat.mean(axis=0),
                    "std52": mat.std(axis=0),
                    "iqr52": np.percentile(mat, 75, axis=0) - np.percentile(mat, 25, axis=0),
                    "diff1": np.abs(np.diff(mat, axis=0)).mean(axis=0),
                    "rssi_s": float(rssis[sel].std()),
                }
            if ok:
                brutas.append({
                    "sessao": arq.name, "dia": dia, "t_rel_s": (t - t_ini) / 1000.0,
                    "classe_id": cid, "nos": info_nos,
                })
            t += stride_ms

    # Auto-calibracao diaria (30s iniciais de EMPTY de cada dia, excluidos da avaliacao)
    dias = sorted(set(j["dia"] for j in brutas))
    baselines = {}
    for d in dias:
        cal_j = [j for j in brutas if j["dia"] == d and j["classe_id"] == 0 and j["t_rel_s"] < CALIB_SEC]
        baselines[d] = {
            no: {
                "mean52": np.mean([j["nos"][no]["mean52"] for j in cal_j], axis=0),
                "std52": np.mean([j["nos"][no]["std52"] for j in cal_j], axis=0) + 1e-4,
                "diff1": np.mean([j["nos"][no]["diff1"] for j in cal_j], axis=0) + 1e-4,
                "iqr52": np.mean([j["nos"][no]["iqr52"] for j in cal_j], axis=0) + 1e-4,
            }
            for no in NOS
        }

    compactas = []
    for j in brutas:
        if j["classe_id"] == 0 and j["t_rel_s"] < (CALIB_SEC + WINDOW_SEC):
            continue
        b = baselines[j["dia"]]
        vec = []
        for no in NOS:
            cur, bn = j["nos"][no], b[no]
            r_std = np.log1p(cur["std52"] / bn["std52"])
            r_dif = np.log1p(cur["diff1"] / bn["diff1"])
            r_iqr = np.log1p(cur["iqr52"] / bn["iqr52"])
            vec.append(np.array([
                float(cur["std52"].mean()), float(np.percentile(cur["std52"], 90)),
                float(cur["diff1"].mean()), float(np.percentile(cur["diff1"], 90)),
                float(cur["iqr52"].mean()),
                float(r_std.mean()), float(np.percentile(r_std, 90)),
                float(r_dif.mean()), float(np.percentile(r_dif, 90)),
                float(r_iqr.mean()),
                float(np.linalg.norm(cur["mean52"] - bn["mean52"])),
                float(cur["rssi_s"]),
            ], dtype=np.float32))
        compactas.append({
            "sessao": j["sessao"], "dia": j["dia"], "classe_id": j["classe_id"],
            "X": np.concatenate(vec),
        })
    return compactas


class FSMHistereseARO:
    """
    Implementacao fiel da Tabela 3.2 e Figura 3.4 do projeto:
      S0: Standby (Vazio)        -> Luz OFF, HVAC ECO (26 C)
      S1: Ocupacao Padrao        -> Luz ON,  HVAC Conforto (23 C)
      S2: Ocupacao Intensa       -> Luz ON,  HVAC Reforcado (21 C)
      S3: Retencao / Histerese   -> Luz ON,  HVAC Transicao Suave (24 C)
    """
    def __init__(self, stride_s=1.5, n_on=2, t_high_s=60.0, t_cool_s=180.0,
                 t_enter_s3_s=60.0, t_off_s=300.0, dyn_ratio_thr=0.70):
        self.stride_s = stride_s
        self.n_on = n_on
        self.w_high = int(round(t_high_s / stride_s))       # 40 janelas (1 min)
        self.w_cool = int(round(t_cool_s / stride_s))       # 120 janelas (3 min)
        self.w_enter_s3 = int(round(t_enter_s3_s / stride_s))  # 40 janelas (1 min)
        self.w_off = int(round(t_off_s / stride_s))         # 200 janelas (5 min)
        self.dyn_ratio_thr = dyn_ratio_thr

        self.estado = 0  # inicia em S0 (Standby)
        self.cnt_occ = 0
        self.cnt_empty = 0
        self.cnt_s3 = 0
        self.cnt_cool = 0
        self.hist_high = deque(maxlen=self.w_high)

    def passo(self, classe_pred):
        ocupado = classe_pred in (1, 2)

        if self.estado == 0:  # S0: Standby
            self.cnt_occ = self.cnt_occ + 1 if ocupado else 0
            if self.cnt_occ >= self.n_on:
                self.estado = 1
                self.cnt_occ = 0
                self.cnt_empty = 0
                self.hist_high.clear()

        elif self.estado == 1:  # S1: Padrao
            self.hist_high.append(1 if classe_pred == 2 else 0)
            self.cnt_empty = self.cnt_empty + 1 if classe_pred == 0 else 0

            if self.cnt_empty >= self.w_enter_s3:
                self.estado = 3
                self.cnt_s3 = 0
                self.cnt_empty = 0
                self.hist_high.clear()
            elif (len(self.hist_high) == self.w_high and
                  (sum(self.hist_high) / self.w_high) >= self.dyn_ratio_thr):
                self.estado = 2
                self.cnt_cool = 0
                self.cnt_empty = 0

        elif self.estado == 2:  # S2: Intensa
            self.cnt_empty = self.cnt_empty + 1 if classe_pred == 0 else 0
            self.cnt_cool = self.cnt_cool + 1 if classe_pred != 2 else 0

            if self.cnt_empty >= self.w_enter_s3:
                self.estado = 3
                self.cnt_s3 = 0
                self.cnt_empty = 0
                self.cnt_cool = 0
            elif self.cnt_cool >= self.w_cool:
                self.estado = 1
                self.cnt_cool = 0
                self.hist_high.clear()

        elif self.estado == 3:  # S3: Histerese
            if ocupado:
                # Qualquer deteccao de presenca retorna imediatamente para S1
                self.estado = 1
                self.cnt_s3 = 0
                self.cnt_empty = 0
                self.hist_high.clear()
            else:
                self.cnt_s3 += 1
                if self.cnt_s3 >= self.w_off:
                    self.estado = 0
                    self.cnt_s3 = 0
                    self.cnt_occ = 0

        luz_on = 0 if self.estado == 0 else 1
        hvac_sp = {0: 26, 1: 23, 2: 21, 3: 24}[self.estado]
        return self.estado, luz_on, hvac_sp


def fatiar_janelas(pool, n_janelas, offset=0):
    """Extrai n_janelas continuas do pool real de teste (com replay ciclico se exceder duracao da sessao)."""
    n = len(pool)
    return [pool[(offset + i) % n] for i in range(n_janelas)]


def contar_chaveamentos(seq):
    arr = np.asarray(seq)
    return int(np.sum(arr[1:] != arr[:-1]))


def plotar_correlacao_temporal(df_sim):
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 300})
    t_min = df_sim["t_min"].values

    fig, axes = plt.subplots(4, 1, figsize=(12.5, 8.6), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.15, 0.9, 1.15]})

    # Painel 1: Ground Truth vs Predicao Bruta CSI
    axes[0].step(t_min, df_sim["gt_cls"], where="post", color="#1f77b4",
                 linewidth=2.2, label="Verdade Terrestre (Ground Truth)")
    axes[0].scatter(t_min, df_sim["pred_ml"], s=9, alpha=0.65, color="#d62728",
                    label="Predição Instantânea CSI (ML Bruto)", zorder=3)
    axes[0].set_yticks([0, 1, 2])
    axes[0].set_yticklabels(["EMPTY (0)", "STATIC (1)", "DYNAMIC (2)"])
    axes[0].set_ylim(-0.35, 2.35)
    axes[0].set_title("(a) Ocupação Real (Ground Truth) vs. Saída Bruta do Classificador CSI (Sessões Inéditas)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="upper right", ncol=2, fontsize=8.5)

    # Painel 2: Estados da FSM (S0..S3) com sombreamento
    cores_s = {0: "#e0e0e0", 1: "#c7e9c0", 2: "#fdd0a2", 3: "#dadaeb"}
    for i in range(len(t_min) - 1):
        axes[1].axvspan(t_min[i], t_min[i + 1], color=cores_s[df_sim["fsm_estado"].iloc[i]], alpha=0.55, lw=0)
    axes[1].step(t_min, df_sim["fsm_estado"], where="post", color="#222222", linewidth=2.0)
    axes[1].set_yticks([0, 1, 2, 3])
    axes[1].set_yticklabels(["S0: Standby", "S1: Padrão", "S2: Intensa", "S3: Histerese"])
    axes[1].set_ylim(-0.35, 3.35)
    axes[1].set_title("(b) Trajetória da Máquina de Estados Finitos (FSM) com Histerese Temporal")
    axes[1].grid(alpha=0.3)
    patches = [
        mpatches.Patch(color=cores_s[0], label="S0 Standby"),
        mpatches.Patch(color=cores_s[1], label="S1 Padrão"),
        mpatches.Patch(color=cores_s[2], label="S2 Intensa"),
        mpatches.Patch(color=cores_s[3], label="S3 Histerese"),
    ]
    axes[1].legend(handles=patches, loc="upper right", ncol=4, fontsize=8)

    # Painel 3: Iluminacao (ML Bruto vs FSM)
    axes[2].step(t_min, df_sim["luz_bruto"], where="post", color="#d62728",
                 linestyle="--", linewidth=1.3, alpha=0.85, label="Iluminação — Acionamento Direto (ML Bruto)")
    axes[2].step(t_min, df_sim["luz_fsm"], where="post", color="#2ca02c",
                 linewidth=2.3, label="Iluminação — Filtrada pela FSM (Histerese)")
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["OFF", "ON (100%)"])
    axes[2].set_ylim(-0.2, 1.25)
    axes[2].set_title("(c) Estabilidade de Atuação na Iluminação (ON/OFF)")
    axes[2].grid(alpha=0.3)
    axes[2].legend(loc="lower left", ncol=2, fontsize=8.5)

    # Painel 4: HVAC Setpoint (ML Bruto vs FSM)
    axes[3].step(t_min, df_sim["hvac_bruto"], where="post", color="#ff7f0e",
                 linestyle="--", linewidth=1.3, alpha=0.85, label="HVAC Setpoint — Direto (ML Bruto)")
    axes[3].step(t_min, df_sim["hvac_fsm"], where="post", color="#1f77b4",
                 linewidth=2.3, label="HVAC Setpoint — Filtrado pela FSM (Feed-Forward + Histerese)")
    axes[3].set_yticks([21, 23, 24, 26])
    axes[3].set_yticklabels(["21°C (Reforç.)", "23°C (Conforto)", "24°C (Suave)", "26°C (ECO)"])
    axes[3].set_ylim(20.2, 26.8)
    axes[3].set_xlabel("Tempo do Ensaio Contínuo (minutos)")
    axes[3].set_title("(d) Estabilidade de Atuação no Sistema de Climatização (HVAC)")
    axes[3].grid(alpha=0.3)
    axes[3].legend(loc="lower right", ncol=2, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(PASTA_SAIDA / "wp5_correlacao_temporal_fsm.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    janelas = carregar_janelas_compactas()
    set_teste = set(SESSOES_TESTE.values())

    treino = [j for j in janelas if j["sessao"] not in set_teste]
    pool_teste = {
        cid: [j for j in janelas if j["sessao"] == nome]
        for cid, nome in SESSOES_TESTE.items()
    }

    X_tr = np.vstack([j["X"] for j in treino])
    y_tr = np.array([j["classe_id"] for j in treino], dtype=int)

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=3,
        class_weight="balanced", random_state=42, n_jobs=1
    )
    clf.fit(X_tr, y_tr)

    # Rotina continua realista (18,0 min = 720 janelas com passo de 1,5s)
    # Cobre todos os 4 estados e todas as 6 transicoes da Figura 3.4
    roteiro = [
        ("1. Vazio Inicial",         0, 1.5, 0),
        ("2. Entrada e Circulacao",  2, 2.5, 0),
        ("3. Trabalho em Bancadas",  1, 4.0, 0),
        ("4. Saida Breve (1,5 min)", 0, 1.5, 60),
        ("5. Retorno as Bancadas",   1, 1.5, 160),
        ("6. Saida Definitiva",      0, 7.0, 0),
    ]

    fsm = FSMHistereseARO(stride_s=STRIDE_SEC)
    registros = []
    idx_global = 0

    print("\n=== DESEMPENHO DO ML BRUTO EM CADA FASE DA ROTINA (SESSÕES INÉDITAS) ===")
    for nome_fase, cid, dur_min, off in roteiro:
        n_w = int(round((dur_min * 60.0) / STRIDE_SEC))
        fatia = fatiar_janelas(pool_teste[cid], n_w, offset=off)
        X_f = np.vstack([j["X"] for j in fatia])
        preds = clf.predict(X_f)
        acc_fase = np.mean(preds == cid) * 100.0
        dist_fase = {c: int(np.sum(preds == c)) for c in (0, 1, 2)}
        print(f"  {nome_fase:26s} | {dur_min:3.1f} min ({n_w:3d} jan) | Acc ML={acc_fase:5.1f}% | Preds={dist_fase}")

        for p in preds:
            p = int(p)
            luz_b = 0 if p == 0 else 1
            hvac_b = {0: 26, 1: 23, 2: 21}[p]
            est_f, luz_f, hvac_f = fsm.passo(p)
            registros.append({
                "idx": idx_global,
                "t_min": (idx_global * STRIDE_SEC) / 60.0,
                "fase": nome_fase,
                "gt_cls": cid,
                "pred_ml": p,
                "luz_bruto": luz_b,
                "hvac_bruto": hvac_b,
                "fsm_estado": est_f,
                "luz_fsm": luz_f,
                "hvac_fsm": hvac_f,
            })
            idx_global += 1

    df_sim = pd.DataFrame(registros)
    df_sim.to_csv(PASTA_SAIDA / "wp5_trace_rotina_fsm.csv", index=False)

    # Metricas de Estabilidade (Secao 5.3)
    chav_luz_bruto = contar_chaveamentos(df_sim["luz_bruto"])
    chav_luz_fsm = contar_chaveamentos(df_sim["luz_fsm"])
    chav_hvac_bruto = contar_chaveamentos(df_sim["hvac_bruto"])
    chav_hvac_fsm = contar_chaveamentos(df_sim["hvac_fsm"])

    # Falsos desligamentos de luz enquanto ha alguem na sala (gt_cls in {1,2})
    occ_mask = df_sim["gt_cls"].isin([1, 2]) & (df_sim["idx"] > 60)
    apagao_bruto = int(np.sum((df_sim.loc[occ_mask, "luz_bruto"] == 0)))
    apagao_fsm = int(np.sum((df_sim.loc[occ_mask, "luz_fsm"] == 0)))

    # Reducao percentual de chaveamentos
    red_luz = (1.0 - chav_luz_fsm / max(chav_luz_bruto, 1)) * 100.0
    red_hvac = (1.0 - chav_hvac_fsm / max(chav_hvac_bruto, 1)) * 100.0

    resumo = pd.DataFrame([
        {
            "metrica": "Chaveamentos Iluminação (ON/OFF)",
            "ml_bruto": chav_luz_bruto,
            "fsm_histerese": chav_luz_fsm,
            "reducao_pct": f"{red_luz:.1f}%",
        },
        {
            "metrica": "Chaveamentos HVAC (Trocas de Setpoint)",
            "ml_bruto": chav_hvac_bruto,
            "fsm_histerese": chav_hvac_fsm,
            "reducao_pct": f"{red_hvac:.1f}%",
        },
        {
            "metrica": "Janelas com Luz Apagada c/ Ocupante Presente",
            "ml_bruto": apagao_bruto,
            "fsm_histerese": apagao_fsm,
            "reducao_pct": f"{(1.0 - apagao_fsm / max(apagao_bruto, 1)) * 100.0:.1f}%" if apagao_bruto > 0 else "0 erros",
        },
    ])
    resumo.to_csv(PASTA_SAIDA / "tabela_wp5_estabilidade.csv", index=False)

    print("\n=== TABELA COMPARATIVA WP5 — ESTABILIDADE DE ATUAÇÃO (18 MIN) ===")
    print(resumo.to_string(index=False))

    # Estados visitados pela FSM
    estados_visitados = sorted(df_sim["fsm_estado"].unique().tolist())
    print(f"\nEstados visitados pela FSM: {['S'+str(s) for s in estados_visitados]}")
    plotar_correlacao_temporal(df_sim)
    print(f"Gráfico e logs salvos em: {PASTA_SAIDA.resolve()}/")


if __name__ == "__main__":
    main()
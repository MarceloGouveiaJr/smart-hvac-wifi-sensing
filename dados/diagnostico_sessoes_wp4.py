#!/usr/bin/env python3

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PASTA_DATASETS = Path("datasets_csi")
CLASSES_VALIDAS = {"EMPTY": 0, "STATIC_WORK": 1, "DYNAMIC_ACTIVE": 2}
NOS = ["node_1", "node_2", "node_3"]
WINDOW_SEC, STRIDE_SEC, MIN_PKTS = 3.0, 1.5, 5
CALIB_SEC = 30.0  # 30s de calibracao automatica (excluido do treino/teste)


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


def carregar_janelas_brutas():
    janelas = []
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
                    "diff1": np.abs(np.diff(mat, axis=0)).mean(axis=0),
                    "rssi_m": float(rssis[sel].mean()),
                    "rssi_s": float(rssis[sel].std()),
                }
            if ok:
                janelas.append({
                    "sessao": arq.name,
                    "dia": dia,
                    "t_rel_s": (t - t_ini) / 1000.0,
                    "classe_id": cid,
                    "classe_nome": cls_nome,
                    "nos": info_nos,
                })
            t += stride_ms
    return janelas


def auditoria_fisica(janelas):
    print("\n=== 1) AUDITORIA FÍSICA POR SESSÃO E POR NÓ ===")
    print(f"{'Sessão':46s} | {'Nó':6s} | {'RSSI':6s} | {'std*1e3':7s} | {'diff*1e3':8s} | {'Dist L2 (EMPTY D1)':18s}")
    print("-" * 108)

    # Referencia EMPTY do primeiro dia
    dias = sorted(set(j["dia"] for j in janelas))
    ref_d1 = {}
    for no in NOS:
        mats = [j["nos"][no]["mean52"] for j in janelas if j["dia"] == dias[0] and j["classe_id"] == 0]
        ref_d1[no] = np.mean(mats, axis=0)

    for sessao in sorted(set(j["sessao"] for j in janelas)):
        js = [j for j in janelas if j["sessao"] == sessao]
        for no in NOS:
            rssi = np.mean([j["nos"][no]["rssi_m"] for j in js])
            std_m = np.mean([j["nos"][no]["std52"].mean() for j in js]) * 1000.0
            dif_m = np.mean([j["nos"][no]["diff1"].mean() for j in js]) * 1000.0
            m52 = np.mean([j["nos"][no]["mean52"] for j in js], axis=0)
            dist = float(np.linalg.norm(m52 - ref_d1[no]))
            print(f"{sessao:46s} | {no:6s} | {rssi:6.1f} | {std_m:7.2f} | {dif_m:8.2f} | {dist:18.4f}")
        print("-" * 108)


def construir_features_calibradas(janelas):
    """
    Calcula o baseline EMPTY usando APENAS os primeiros 30s da sessao EMPTY de cada dia
    e remove esses 30s do conjunto de avaliacao (sem data leakage).
    """
    dias = sorted(set(j["dia"] for j in janelas))
    baselines = {}
    for d in dias:
        cal_j = [j for j in janelas if j["dia"] == d and j["classe_id"] == 0 and j["t_rel_s"] < CALIB_SEC]
        baselines[d] = {}
        for no in NOS:
            baselines[d][no] = {
                "mean52": np.mean([j["nos"][no]["mean52"] for j in cal_j], axis=0),
                "std52": np.mean([j["nos"][no]["std52"] for j in cal_j], axis=0) + 1e-4,
                "diff1": np.mean([j["nos"][no]["diff1"] for j in cal_j], axis=0) + 1e-4,
                "rssi_m": float(np.mean([j["nos"][no]["rssi_m"] for j in cal_j])),
            }

    filtradas = []
    for j in janelas:
        # Exclui os 30s usados na calibracao (mais 3s de guarda)
        if j["classe_id"] == 0 and j["t_rel_s"] < (CALIB_SEC + WINDOW_SEC):
            continue
        b = baselines[j["dia"]]
        feats = []
        for no in NOS:
            cur = j["nos"][no]
            bn = b[no]
            delta_mean = np.abs(cur["mean52"] - bn["mean52"])
            ratio_std = np.log1p(cur["std52"] / bn["std52"])
            ratio_diff = np.log1p(cur["diff1"] / bn["diff1"])
            resumo = np.array([
                float(np.linalg.norm(cur["mean52"] - bn["mean52"])),
                float(delta_mean.mean()),
                float(ratio_std.mean()),
                float(ratio_std.max()),
                float(ratio_diff.mean()),
                float(abs(cur["rssi_m"] - bn["rssi_m"])),
                float(cur["rssi_s"]),
            ], dtype=np.float32)
            feats.append(np.concatenate([delta_mean, ratio_std, ratio_diff, resumo]))
        filtradas.append({
            "sessao": j["sessao"],
            "dia": j["dia"],
            "classe_id": j["classe_id"],
            "X_cal": np.concatenate(feats),
        })
    return filtradas


def avaliar_calibrado(j_cal):
    modelos = {
        "Random Forest": lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
        "SVM (RBF)": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=42)),
        "MLP (64-32)": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=42)),
    }

    # 1) CV 5-Blocos
    sessoes = sorted(set(j["sessao"] for j in j_cal))
    blocos = {f: [] for f in range(5)}
    for s in sessoes:
        js = [j for j in j_cal if j["sessao"] == s]
        for f, parte in enumerate(np.array_split(js, 5)):
            blocos[f].extend(list(parte))

    # 2) Inter-Sessao (3 classes)
    tr_is, te_is = [], []
    for c in (0, 1, 2):
        sc = sorted(set(j["sessao"] for j in j_cal if j["classe_id"] == c))
        for j in j_cal:
            if j["classe_id"] == c:
                (te_is if j["sessao"] == sc[-1] else tr_is).append(j)

    # 3) Inter-Dias (Dia 1 -> Dia 2, EMPTY vs STATIC)
    dias = sorted(set(j["dia"] for j in j_cal))
    tr_id = [j for j in j_cal if j["dia"] == dias[0] and j["classe_id"] in (0, 1)]
    te_id = [j for j in j_cal if j["dia"] == dias[-1] and j["classe_id"] in (0, 1)]

    print("\n=== 2) RESULTADOS COM AUTO-CALIBRAÇÃO DIÁRIA (30s DE EMPTY DO DIA, SEM LEAKAGE) ===")
    linhas = []
    for nome, fn in modelos.items():
        accs_cv = []
        for f in range(5):
            va = blocos[f]
            tr = [j for k in range(5) if k != f for j in blocos[k]]
            clf = fn().fit(np.vstack([j["X_cal"] for j in tr]), [j["classe_id"] for j in tr])
            accs_cv.append(accuracy_score([j["classe_id"] for j in va], clf.predict(np.vstack([j["X_cal"] for j in va]))))

        clf_is = fn().fit(np.vstack([j["X_cal"] for j in tr_is]), [j["classe_id"] for j in tr_is])
        pred_is = clf_is.predict(np.vstack([j["X_cal"] for j in te_is]))
        y_is = [j["classe_id"] for j in te_is]

        clf_id = fn().fit(np.vstack([j["X_cal"] for j in tr_id]), [j["classe_id"] for j in tr_id])
        pred_id = clf_id.predict(np.vstack([j["X_cal"] for j in te_id]))
        y_id = [j["classe_id"] for j in te_id]

        linhas.append({
            "modelo": nome,
            "cv5_acc_pct": np.mean(accs_cv) * 100,
            "intersessao_acc_pct": accuracy_score(y_is, pred_is) * 100,
            "intersessao_f1": f1_score(y_is, pred_is, average="macro"),
            "interdias_acc_pct": accuracy_score(y_id, pred_id) * 100,
            "interdias_f1": f1_score(y_id, pred_id, average="macro"),
        })
        if nome == "Random Forest":
            print("\n--- Relatório Inter-Sessão (X_cal | Random Forest) ---")
            print(classification_report(y_is, pred_is, target_names=["EMPTY", "STATIC_WORK", "DYNAMIC_ACTIVE"], digits=4, zero_division=0))

    print(pd.DataFrame(linhas).to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def main():
    janelas = carregar_janelas_brutas()
    auditoria_fisica(janelas)
    j_cal = construir_features_calibradas(janelas)
    avaliar_calibrado(j_cal)


if __name__ == "__main__":
    main()
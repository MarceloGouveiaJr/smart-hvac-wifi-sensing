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
PASTA_SAIDA = Path("resultados_wp4")
PASTA_SAIDA.mkdir(exist_ok=True)

CLASSES_VALIDAS = {"EMPTY": 0, "STATIC_WORK": 1, "DYNAMIC_ACTIVE": 2}
NOS = ["node_1", "node_2", "node_3"]
WINDOW_SEC, STRIDE_SEC, MIN_PKTS = 3.0, 1.5, 5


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


def construir_janelas():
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

        t, t_fim = t_ms.min(), t_ms.max()
        win_ms, stride_ms = int(WINDOW_SEC * 1000), int(STRIDE_SEC * 1000)

        while t + win_ms <= t_fim:
            f_full, f_dyn = [], []
            ok = True
            for no in NOS:
                idxs = idx_no[no]
                sel = idxs[(t_ms[idxs] >= t) & (t_ms[idxs] < t + win_ms)]
                if len(sel) < MIN_PKTS:
                    ok = False
                    break
                mat = filtrar_outliers_mad(amps_mat[sel])
                mean52 = mat.mean(axis=0)
                std52 = mat.std(axis=0)
                iqr52 = np.percentile(mat, 75, axis=0) - np.percentile(mat, 25, axis=0)
                diff1 = np.abs(np.diff(mat, axis=0)).mean(axis=0)  # velocidade de variacao pacote-a-pacote

                # Resumos escalares invariantes ao dominio (energia de variacao do enlace)
                resumo_dyn = np.array([
                    std52.mean(), std52.max(), np.percentile(std52, 90),
                    iqr52.mean(), diff1.mean(), diff1.max(),
                    float(rssis[sel].std()),
                    float(np.abs(np.diff(rssis[sel])).mean()) if len(sel) > 1 else 0.0,
                ], dtype=np.float32)

                f_full.append(np.concatenate([mean52, std52, [float(rssis[sel].mean()), float(rssis[sel].std())]]))
                f_dyn.append(np.concatenate([std52, iqr52, diff1, resumo_dyn]))

            if ok:
                janelas.append({
                    "sessao": arq.name, "dia": dia, "classe_id": cid,
                    "X_full": np.concatenate(f_full),
                    "X_dyn": np.concatenate(f_dyn),
                })
            t += stride_ms
    return janelas


def modelos_dict():
    return {
        "Random Forest": lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
        "SVM (RBF)": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=42)),
        "MLP (64-32)": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=42)),
    }


def avaliar_cenario(janelas, chave_x):
    sessoes = sorted(set(j["sessao"] for j in janelas))
    # CV 5-blocos
    blocos = {f: [] for f in range(5)}
    for s in sessoes:
        js = [j for j in janelas if j["sessao"] == s]
        for f, parte in enumerate(np.array_split(js, 5)):
            blocos[f].extend(list(parte))

    # Inter-sessao (ultima sessao de cada classe como teste)
    tr_is, te_is = [], []
    for c in (0, 1, 2):
        sc = sorted(set(j["sessao"] for j in janelas if j["classe_id"] == c))
        for j in janelas:
            if j["classe_id"] == c:
                (te_is if j["sessao"] == sc[-1] else tr_is).append(j)

    # Inter-dias (Dia 1 -> Dia 2, EMPTY vs STATIC_WORK)
    dias = sorted(set(j["dia"] for j in janelas))
    tr_id = [j for j in janelas if j["dia"] == dias[0] and j["classe_id"] in (0, 1)]
    te_id = [j for j in janelas if j["dia"] == dias[-1] and j["classe_id"] in (0, 1)]

    linhas = []
    for nome, fn in modelos_dict().items():
        # CV5
        accs_cv = []
        for f in range(5):
            va = blocos[f]
            tr = [j for k in range(5) if k != f for j in blocos[k]]
            clf = fn().fit(np.vstack([j[chave_x] for j in tr]), [j["classe_id"] for j in tr])
            accs_cv.append(accuracy_score([j["classe_id"] for j in va], clf.predict(np.vstack([j[chave_x] for j in va]))))

        # Inter-sessao
        clf_is = fn().fit(np.vstack([j[chave_x] for j in tr_is]), [j["classe_id"] for j in tr_is])
        pred_is = clf_is.predict(np.vstack([j[chave_x] for j in te_is]))
        y_is = [j["classe_id"] for j in te_is]
        acc_is, f1_is = accuracy_score(y_is, pred_is) * 100, f1_score(y_is, pred_is, average="macro")

        # Inter-dias
        clf_id = fn().fit(np.vstack([j[chave_x] for j in tr_id]), [j["classe_id"] for j in tr_id])
        pred_id = clf_id.predict(np.vstack([j[chave_x] for j in te_id]))
        y_id = [j["classe_id"] for j in te_id]
        acc_id, f1_id = accuracy_score(y_id, pred_id) * 100, f1_score(y_id, pred_id, average="macro")

        linhas.append({
            "feature_set": chave_x,
            "modelo": nome,
            "cv5_acc_pct": np.mean(accs_cv) * 100,
            "intersessao_acc_pct": acc_is,
            "intersessao_f1": f1_is,
            "interdias_acc_pct": acc_id,
            "interdias_f1": f1_id,
        })
        if chave_x == "X_dyn" and nome == "Random Forest":
            print("\n--- Relatorio Inter-Sessao (X_dyn | Random Forest) ---")
            print(classification_report(y_is, pred_is, target_names=["EMPTY", "STATIC_WORK", "DYNAMIC_ACTIVE"], digits=4))
    return linhas


def main():
    janelas = construir_janelas()
    res = avaliar_cenario(janelas, "X_full") + avaliar_cenario(janelas, "X_dyn")
    df = pd.DataFrame(res)
    df.to_csv(PASTA_SAIDA / "ablacao_invariancia_wp4.csv", index=False, float_format="%.4f")
    print("\n=== COMPARATIVO DE ABLAÇÃO: COMPLETO (X_full) vs. DINÂMICO INVARIANTE (X_dyn) ===")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
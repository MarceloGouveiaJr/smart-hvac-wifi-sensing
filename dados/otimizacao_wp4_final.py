#!/usr/bin/env python3

import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PASTA_DATASETS = Path("datasets_csi")
PASTA_SAIDA = Path("resultados_wp4")
PASTA_SAIDA.mkdir(exist_ok=True)

CLASSES_VALIDAS = {"EMPTY": 0, "STATIC_WORK": 1, "DYNAMIC_ACTIVE": 2}
NOS = ["node_1", "node_2", "node_3"]
WINDOW_SEC, STRIDE_SEC, MIN_PKTS, CALIB_SEC = 3.0, 1.5, 5, 30.0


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


def carregar_janelas():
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
                    "iqr52": np.percentile(mat, 75, axis=0) - np.percentile(mat, 25, axis=0),
                    "diff1": np.abs(np.diff(mat, axis=0)).mean(axis=0),
                    "rssi_m": float(rssis[sel].mean()),
                    "rssi_s": float(rssis[sel].std()),
                    "rssi_d": float(np.abs(np.diff(rssis[sel])).mean()) if len(sel) > 1 else 0.0,
                }
            if ok:
                janelas.append({
                    "sessao": arq.name, "dia": dia, "t_rel_s": (t - t_ini) / 1000.0,
                    "classe_id": cid, "nos": info_nos,
                })
            t += stride_ms
    return janelas


def extrair_features_compactas(janelas):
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
                "iqr52": np.mean([j["nos"][no]["iqr52"] for j in cal_j], axis=0) + 1e-4,
            }

    saida = []
    for j in janelas:
        if j["classe_id"] == 0 and j["t_rel_s"] < (CALIB_SEC + WINDOW_SEC):
            continue
        b = baselines[j["dia"]]
        por_no = {}
        for no in NOS:
            cur, bn = j["nos"][no], b[no]
            r_std = np.log1p(cur["std52"] / bn["std52"])
            r_dif = np.log1p(cur["diff1"] / bn["diff1"])
            r_iqr = np.log1p(cur["iqr52"] / bn["iqr52"])
            # 12 atributos compactos invariantes a posicao/bancada por no
            por_no[no] = np.array([
                float(cur["std52"].mean()),
                float(np.percentile(cur["std52"], 90)),
                float(cur["diff1"].mean()),
                float(np.percentile(cur["diff1"], 90)),
                float(cur["iqr52"].mean()),
                float(r_std.mean()),
                float(np.percentile(r_std, 90)),
                float(r_dif.mean()),
                float(np.percentile(r_dif, 90)),
                float(r_iqr.mean()),
                float(np.linalg.norm(cur["mean52"] - bn["mean52"])),  # deslocamento escalar L2 vs EMPTY
                float(cur["rssi_s"]),
            ], dtype=np.float32)
        saida.append({
            "sessao": j["sessao"], "dia": j["dia"], "classe_id": j["classe_id"],
            "por_no": por_no,
        })
    return saida, baselines


def montar_xy(lista, subset_nos):
    X = np.vstack([np.concatenate([j["por_no"][n] for n in subset_nos]) for j in lista])
    y = np.array([j["classe_id"] for j in lista], dtype=int)
    return X, y


def modelos_dict():
    return {
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "SVM (RBF)": lambda: make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced",
                probability=True, random_state=42),
        ),
        "MLP (32-16)": lambda: make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=500,
                          early_stopping=True, random_state=42),
        ),
    }


def avaliar_todos_pares_intersessao(j_comp, fn, subset_nos):
    """Avalia todas as combinacoes possiveis de 1 sessao de teste por classe (robustez total)."""
    s0 = sorted(set(j["sessao"] for j in j_comp if j["classe_id"] == 0))
    s1 = sorted(set(j["sessao"] for j in j_comp if j["classe_id"] == 1))
    s2 = sorted(set(j["sessao"] for j in j_comp if j["classe_id"] == 2))

    accs, f1s = [], []
    y_all, p_all = [], []
    for a in s0:
        for b in s1:
            for c in s2:
                te_set = {a, b, c}
                tr = [j for j in j_comp if j["sessao"] not in te_set]
                te = [j for j in j_comp if j["sessao"] in te_set]
                X_tr, y_tr = montar_xy(tr, subset_nos)
                X_te, y_te = montar_xy(te, subset_nos)
                clf = fn().fit(X_tr, y_tr)
                pred = clf.predict(X_te)
                accs.append(accuracy_score(y_te, pred) * 100.0)
                f1s.append(f1_score(y_te, pred, average="macro"))
                y_all.extend(y_te)
                p_all.extend(pred)
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(f1s)), np.array(y_all), np.array(p_all)


def main():
    janelas = carregar_janelas()
    j_comp, baselines = extrair_features_compactas(janelas)

    sessoes = sorted(set(j["sessao"] for j in j_comp))
    blocos = {f: [] for f in range(5)}
    for s in sessoes:
        js = [j for j in j_comp if j["sessao"] == s]
        for f, parte in enumerate(np.array_split(js, 5)):
            blocos[f].extend(list(parte))

    dias = sorted(set(j["dia"] for j in j_comp))
    tr_id = [j for j in j_comp if j["dia"] == dias[0] and j["classe_id"] in (0, 1)]
    te_id = [j for j in j_comp if j["dia"] == dias[-1] and j["classe_id"] in (0, 1)]

    conjuntos_nos = {
        "3 nós (node_1+2+3)": ("node_1", "node_2", "node_3"),
        "2 nós Alta SNR (node_2+3)": ("node_2", "node_3"),
    }

    linhas = []
    melhor_score, melhor_pack = -1.0, None

    for nome_cfg, subset in conjuntos_nos.items():
        for nome_m, fn in modelos_dict().items():
            # CV 5-blocos
            accs_cv = []
            for f in range(5):
                va = blocos[f]
                tr = [j for k in range(5) if k != f for j in blocos[k]]
                X_tr, y_tr = montar_xy(tr, subset)
                X_va, y_va = montar_xy(va, subset)
                clf = fn().fit(X_tr, y_tr)
                accs_cv.append(accuracy_score(y_va, clf.predict(X_va)) * 100.0)

            # Todas as 12 combinacoes inter-sessao (2 EMPTY x 3 STATIC x 2 DYNAMIC)
            is_acc, is_std, is_f1, y_all, p_all = avaliar_todos_pares_intersessao(j_comp, fn, subset)

            # Inter-dias (Dia 1 -> Dia 2)
            X_d1, y_d1 = montar_xy(tr_id, subset)
            X_d2, y_d2 = montar_xy(te_id, subset)
            clf_id = fn().fit(X_d1, y_d1)
            pred_id = clf_id.predict(X_d2)
            id_acc = accuracy_score(y_d2, pred_id) * 100.0

            # Tempo de inferencia
            X_full, y_full = montar_xy(j_comp, subset)
            clf_final = fn().fit(X_full, y_full)
            if hasattr(clf_final, "n_jobs"):
                clf_final.set_params(n_jobs=1)
            t0 = time.perf_counter()
            for _ in range(300):
                _ = clf_final.predict(X_full[0:1])
            inf_ms = ((time.perf_counter() - t0) / 300.0) * 1000.0

            linhas.append({
                "sensores": nome_cfg,
                "modelo": nome_m,
                "cv5_acc_pct": np.mean(accs_cv),
                "intersessao_12x_acc": is_acc,
                "intersessao_12x_std": is_std,
                "intersessao_12x_f1": is_f1,
                "interdias_acc_pct": id_acc,
                "inf_ms": inf_ms,
            })

            if is_f1 > melhor_score:
                melhor_score = is_f1
                melhor_pack = (nome_cfg, nome_m, subset, clf_final, y_all, p_all)

    df_res = pd.DataFrame(linhas)
    df_res.to_csv(PASTA_SAIDA / "otimizacao_generalizacao_wp4.csv", index=False, float_format="%.4f")
    print("\n=== FECHAMENTO WP4: FEATURES COMPACTAS CALIBRADAS (12 COMBINAÇÕES INTER-SESSÃO) ===")
    print(df_res.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    nome_cfg, nome_m, subset, clf_final, y_all, p_all = melhor_pack
    print(f"\n=== MELHOR MODELO GENERALIZÁVEL: {nome_m} | {nome_cfg} ===")
    print(classification_report(y_all, p_all, target_names=["EMPTY", "STATIC_WORK", "DYNAMIC_ACTIVE"], digits=4))
    cm = confusion_matrix(y_all, p_all, normalize="true") * 100.0
    print("Matriz de Confusão Normalizada (%) — Agregado das 12 combinações Inter-Sessão:")
    print(pd.DataFrame(cm, index=["EMPTY", "STATIC", "DYNAMIC"], columns=["EMPTY", "STATIC", "DYNAMIC"]).round(2))

    joblib.dump({
        "modelo": clf_final,
        "nome_modelo": nome_m,
        "sensores": subset,
        "baselines": baselines,
        "window_sec": WINDOW_SEC,
    }, PASTA_SAIDA / "modelo_csi_wp5_generalizavel.joblib")
    print(f"\nModelo generalizável salvo em: {PASTA_SAIDA / 'modelo_csi_wp5_generalizavel.joblib'}")


if __name__ == "__main__":
    main()
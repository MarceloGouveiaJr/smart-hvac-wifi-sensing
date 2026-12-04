#!/usr/bin/env python3

import json
import re
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PASTA_DATASETS = Path("datasets_csi")
PASTA_SAIDA = Path("resultados_wp4")
PASTA_SAIDA.mkdir(exist_ok=True)

CLASSES_VALIDAS = {
    "EMPTY": 0,
    "STATIC_WORK": 1,
    "DYNAMIC_ACTIVE": 2,
}
NOS = ["node_1", "node_2", "node_3"]

WINDOW_SEC = 3.0
STRIDE_SEC = 1.5
MIN_PKTS_POR_NO = 5


def extrair_data_sessao(nome_arquivo):
    m = re.search(r"_(20\d{6})_", nome_arquivo)
    return m.group(1) if m else "desconhecido"


def extrair_52_amplitudes(csi_raw_str):
    arr = np.asarray(json.loads(csi_raw_str), dtype=np.float32)
    n = len(arr)
    if n < 128:
        return None
    pares = arr.reshape(-1, 2)
    mags = np.hypot(pares[:, 0], pares[:, 1])
    if n >= 256:
        amp52 = np.concatenate([mags[65:91], mags[102:128]])
    else:
        amp52 = np.concatenate([mags[2:28], mags[38:64]])
    norma = np.linalg.norm(amp52)
    if norma < 1e-6:
        return None
    return amp52 / norma


def filtrar_outliers_mad(matriz, limiar=3.5):
    if len(matriz) < 4:
        return matriz
    med = np.median(matriz, axis=0)
    mad = np.median(np.abs(matriz - med), axis=0) + 1e-6
    z_mod = 0.6745 * np.abs(matriz - med) / mad
    return np.where(z_mod > limiar, med, matriz)


def construir_janelas():
    arquivos = sorted(PASTA_DATASETS.glob("csi_c*.csv"))
    janelas = []
    sessoes_info = []

    for arq in arquivos:
        nome_upper = arq.name.upper()
        if any(tag in nome_upper for tag in ("ISAC", "ROTINA", "TESTE")):
            continue

        df = pd.read_csv(arq)
        if df.empty:
            continue
        classe_nome = str(df["classe_nome"].iloc[0]).strip().upper()
        if classe_nome not in CLASSES_VALIDAS:
            continue
        classe_id = CLASSES_VALIDAS[classe_nome]
        dia = extrair_data_sessao(arq.name)

        amps = [extrair_52_amplitudes(s) for s in df["csi_raw"]]
        mask_ok = [a is not None for a in amps]
        df = df.loc[mask_ok].copy().reset_index(drop=True)
        amps_mat = np.vstack([a for a in amps if a is not None])

        t_ms = df["timestamp_rpi_ms"].values
        t_ini, t_fim = t_ms.min(), t_ms.max()
        win_ms = int(WINDOW_SEC * 1000)
        stride_ms = int(STRIDE_SEC * 1000)

        idx_por_no = {no: np.where(df["node_id"].values == no)[0] for no in NOS}
        rssis = df["rssi"].values.astype(np.float32)

        qtd_sessao = 0
        t = t_ini
        while t + win_ms <= t_fim:
            feats_no = {}
            valido = True
            for no in NOS:
                idxs = idx_por_no[no]
                sel = idxs[(t_ms[idxs] >= t) & (t_ms[idxs] < t + win_ms)]
                if len(sel) < MIN_PKTS_POR_NO:
                    valido = False
                    break
                mat_win = filtrar_outliers_mad(amps_mat[sel])
                mean52 = mat_win.mean(axis=0)
                std52 = mat_win.std(axis=0)
                rssi_m = float(rssis[sel].mean())
                rssi_s = float(rssis[sel].std())
                feats_no[no] = np.concatenate([mean52, std52, [rssi_m, rssi_s]])

            if valido:
                janelas.append({
                    "sessao": arq.name,
                    "dia": dia,
                    "t_rel_s": (t - t_ini) / 1000.0,
                    "classe_id": classe_id,
                    "classe_nome": classe_nome,
                    "node_1": feats_no["node_1"],
                    "node_2": feats_no["node_2"],
                    "node_3": feats_no["node_3"],
                })
                qtd_sessao += 1
            t += stride_ms

        sessoes_info.append((arq.name, dia, classe_nome, len(df), qtd_sessao))

    print("\n=== SESSÕES CARREGADAS PARA O WP4 ===")
    for nome, dia, cls, n_pkt, n_win in sessoes_info:
        print(f"  {nome:46s} | {dia} | {cls:14s} | pkts={n_pkt:5d} | janelas={n_win:4d}")
    return janelas


def montar_matriz(janelas, subset_nos):
    X = np.vstack([np.concatenate([j[n] for n in subset_nos]) for j in janelas])
    y = np.array([j["classe_id"] for j in janelas], dtype=int)
    return X, y


def split_temporal_80_20(janelas, guard_windows=1):
    treino, teste = [], []
    sessoes = sorted(set(j["sessao"] for j in janelas))
    for s in sessoes:
        js = [j for j in janelas if j["sessao"] == s]
        corte = int(0.8 * len(js))
        treino.extend(js[:max(1, corte - guard_windows)])
        teste.extend(js[corte:])
    return treino, teste


def validacao_blocos_temporais(janelas, modelo_fn, subset_nos, k=5):
    sessoes = sorted(set(j["sessao"] for j in janelas))
    blocos = {fold: [] for fold in range(k)}
    for s in sessoes:
        js = [j for j in janelas if j["sessao"] == s]
        for fold, parte in enumerate(np.array_split(js, k)):
            blocos[fold].extend(list(parte))

    accs, f1s = [], []
    for fold in range(k):
        val_j = blocos[fold]
        tr_j = [j for f in range(k) if f != fold for j in blocos[f]]
        X_tr, y_tr = montar_matriz(tr_j, subset_nos)
        X_va, y_va = montar_matriz(val_j, subset_nos)
        clf = modelo_fn()
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_va)
        accs.append(accuracy_score(y_va, pred))
        f1s.append(f1_score(y_va, pred, average="macro"))
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(f1s))


def split_inter_sessao(janelas):
    """Separa 1 sessao inteira por classe para teste (a ultima de cada classe) e o restante para treino."""
    treino, teste = [], []
    classes = sorted(set(j["classe_id"] for j in janelas))
    sessoes_teste = []
    for c in classes:
        sess_c = sorted(set(j["sessao"] for j in janelas if j["classe_id"] == c))
        if len(sess_c) < 2:
            return None, None, []
        s_te = sess_c[-1]
        sessoes_teste.append(s_te)
        for j in janelas:
            if j["classe_id"] == c:
                if j["sessao"] == s_te:
                    teste.append(j)
                else:
                    treino.append(j)
    return treino, teste, sessoes_teste


def criar_modelos():
    return {
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "SVM (RBF)": lambda: make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced",
                probability=True, random_state=42),
        ),
        "MLP (64-32)": lambda: make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=500,
                early_stopping=True, random_state=42
            ),
        ),
    }


def medir_inferencia_ms(modelo, X_test, n_rep=300):
    # Evita overhead artificial do joblib em inferencia unitaria no Random Forest
    if hasattr(modelo, "n_jobs"):
        modelo.set_params(n_jobs=1)
    amostra = X_test[0:1]
    _ = modelo.predict(amostra)
    t0 = time.perf_counter()
    for _ in range(n_rep):
        _ = modelo.predict(amostra)
    return ((time.perf_counter() - t0) / n_rep) * 1000.0


def plotar_perfil_subportadoras(janelas, classes_presentes):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.4), sharex=True)
    cores = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}
    nomes = {0: "EMPTY (C0)", 1: "STATIC_WORK (C1)", 2: "DYNAMIC_ACTIVE (C2)"}
    sub_x = np.arange(1, 53)

    for col, no in enumerate(NOS):
        for cid in classes_presentes:
            mats = np.vstack([j[no] for j in janelas if j["classe_id"] == cid])
            mean52 = mats[:, :52].mean(axis=0)
            std_entre = mats[:, :52].std(axis=0)
            var_intra = mats[:, 52:104].mean(axis=0)

            axes[0, col].plot(sub_x, mean52, label=nomes[cid], color=cores[cid], linewidth=1.6)
            axes[0, col].fill_between(
                sub_x, mean52 - std_entre, mean52 + std_entre,
                color=cores[cid], alpha=0.14
            )
            axes[1, col].plot(sub_x, var_intra, label=nomes[cid], color=cores[cid], linewidth=1.6)

        axes[0, col].set_title(f"{no.upper()} — Perfil Espectral Médio")
        axes[1, col].set_title(f"{no.upper()} — Desvio Padrão Temporal (Intra-Janela)")
        axes[1, col].set_xlabel("Índice da Subportadora OFDM (1 a 52)")
        axes[0, col].grid(alpha=0.3)
        axes[1, col].grid(alpha=0.3)

    axes[0, 0].set_ylabel("Amplitude Normalizada ($L_2$)")
    axes[1, 0].set_ylabel("Desvio Padrão Temporal")
    axes[0, 2].legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(PASTA_SAIDA / "perfil_subportadoras_csi.png", dpi=300, bbox_inches="tight")
    plt.close()


def plotar_matrizes_confusao(resultados_modelos, nomes_classes, sufixo="wp4"):
    n = len(resultados_modelos)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.2))
    if n == 1:
        axes = [axes]

    for ax, (nome, res) in zip(axes, resultados_modelos.items()):
        cm = res["cm_norm"] * 100.0
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(nomes_classes)))
        ax.set_yticks(range(len(nomes_classes)))
        ax.set_xticklabels(nomes_classes, rotation=22, ha="right", fontsize=8.5)
        ax.set_yticklabels(nomes_classes, fontsize=8.5)
        ax.set_xlabel("Classe Predita")
        ax.set_ylabel("Classe Real")
        ax.set_title(f"{nome}\nAcc={res['acc']*100:.1f}% | F1={res['f1']:.3f}")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                cor_txt = "white" if cm[i, j] > 55 else "black"
                ax.text(j, i, f"{cm[i, j]:.1f}%", ha="center", va="center",
                        color=cor_txt, fontweight="bold", fontsize=9.2)

    plt.tight_layout()
    plt.savefig(PASTA_SAIDA / f"matrizes_confusao_{sufixo}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plotar_ganho_espacial(df_esp, nome_modelo):
    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    x = np.arange(len(df_esp))
    w = 0.34
    b1 = ax.bar(x - w/2 - 0.02, df_esp["acc_test_pct"], width=w,
                label="Acurácia Teste 80/20 (%)", color="#1f77b4")
    b2 = ax.bar(x + w/2 + 0.02, df_esp["cv5_acc_pct"], width=w,
                label="Acurácia CV 5-Blocos (%)", color="#2ca02c")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h),
                        ha="center", va="bottom", fontsize=7.8, xytext=(0, 3),
                        textcoords="offset points")

    ymin = max(0, min(df_esp["acc_test_pct"].min(), df_esp["cv5_acc_pct"].min()) - 10)
    ax.set_xticks(x)
    ax.set_xticklabels(df_esp["configuracao"], rotation=18, ha="right")
    ax.set_ylim(ymin, 106)
    ax.set_ylabel("Acurácia (%)")
    ax.set_title(f"Ganho Espacial Multi-Estático (1 vs. 2 vs. 3 ESP32s) — {nome_modelo}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PASTA_SAIDA / "ganho_espacial_multiestatico.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    janelas = construir_janelas()
    if not janelas:
        print("Nenhuma janela valida encontrada em datasets_csi/.")
        return

    classes_presentes = sorted(set(j["classe_id"] for j in janelas))
    id_para_nome = {v: k for k, v in CLASSES_VALIDAS.items()}
    nomes_classes = [id_para_nome[c] for c in classes_presentes]

    contagem_cls = {id_para_nome[c]: sum(1 for j in janelas if j["classe_id"] == c) for c in classes_presentes}
    print(f"\nTotal de janelas sincronizadas (3 nos): {len(janelas)} | Distribuicao: {contagem_cls}")

    # 1. Grafico espectral das 52 subportadoras
    plotar_perfil_subportadoras(janelas, classes_presentes)

    # 2. Split temporal 80/20 + CV 5-Blocos
    j_tr, j_te = split_temporal_80_20(janelas, guard_windows=1)
    X_tr, y_tr = montar_matriz(j_tr, NOS)
    X_te, y_te = montar_matriz(j_te, NOS)
    print(f"Split Temporal 80/20 -> Treino: {len(y_tr)} | Teste: {len(y_te)} | Features: {X_tr.shape[1]}")

    modelos = criar_modelos()
    resultados = {}
    linhas_tabela = []
    melhor_nome, melhor_f1, melhor_clf = None, -1.0, None

    print("\n=== 1) COMPARATIVO DE MODELOS — SPLIT 80/20 + CV 5-BLOCOS (3 ESP32s) ===")
    for nome, fn in modelos.items():
        clf = fn()
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_te)

        acc = accuracy_score(y_te, pred)
        f1 = f1_score(y_te, pred, average="macro")
        cm_norm = confusion_matrix(y_te, pred, labels=classes_presentes, normalize="true")
        cv_acc, cv_std, cv_f1 = validacao_blocos_temporais(janelas, fn, NOS, k=5)
        inf_ms = medir_inferencia_ms(clf, X_te)

        resultados[nome] = {"acc": acc, "f1": f1, "cm_norm": cm_norm}
        linhas_tabela.append({
            "modelo": nome,
            "acc_80_20_pct": acc * 100,
            "f1_macro_80_20": f1,
            "cv5_acc_pct": cv_acc * 100,
            "cv5_std_pct": cv_std * 100,
            "cv5_f1_macro": cv_f1,
            "inferencia_ms": inf_ms,
        })

        print(f"\n--- {nome} ---")
        print(f"  Teste 80/20: Acc={acc*100:.2f}% | F1-Macro={f1:.4f} | Inferencia={inf_ms:.3f} ms/janela")
        print(f"  CV 5-Blocos: Acc={cv_acc*100:.2f}% ± {cv_std*100:.2f}% | F1-Macro={cv_f1:.4f}")
        print(classification_report(y_te, pred, labels=classes_presentes,
                                    target_names=nomes_classes, digits=4))

        if cv_f1 > melhor_f1:
            melhor_f1 = cv_f1
            melhor_nome = nome
            melhor_clf = clf

    pd.DataFrame(linhas_tabela).to_csv(
        PASTA_SAIDA / "comparativo_modelos_wp4.csv", index=False, float_format="%.4f"
    )
    plotar_matrizes_confusao(resultados, nomes_classes, sufixo="wp4")

    # Salva melhor modelo (treinado em 80% ou no dataset completo se quiser usar na RPi)
    joblib.dump({
        "modelo": melhor_clf,
        "nome_modelo": melhor_nome,
        "classes": id_para_nome,
        "classes_presentes": classes_presentes,
        "window_sec": WINDOW_SEC,
        "nos": NOS,
    }, PASTA_SAIDA / "modelo_csi_best.joblib")
    print(f"Melhor modelo salvo ({melhor_nome}): {PASTA_SAIDA / 'modelo_csi_best.joblib'}")

    # 3. Validacao rigorosa Inter-Sessao (treina em sessoes A, testa em sessoes ineditas B)
    j_is_tr, j_is_te, sess_te = split_inter_sessao(janelas)
    if j_is_tr and j_is_te:
        X_istr, y_istr = montar_matriz(j_is_tr, NOS)
        X_iste, y_iste = montar_matriz(j_is_te, NOS)
        print(f"\n=== 2) GENERALIZAÇÃO INTER-SESSÃO (Sessões de Teste Inéditas: {sess_te}) ===")
        res_is = {}
        linhas_is = []
        for nome, fn in modelos.items():
            clf = fn()
            clf.fit(X_istr, y_istr)
            pred = clf.predict(X_iste)
            acc = accuracy_score(y_iste, pred)
            f1 = f1_score(y_iste, pred, average="macro")
            cm_norm = confusion_matrix(y_iste, pred, labels=classes_presentes, normalize="true")
            res_is[nome] = {"acc": acc, "f1": f1, "cm_norm": cm_norm}
            linhas_is.append({"modelo": nome, "acc_intersessao_pct": acc * 100, "f1_macro": f1})
            print(f"  {nome:15s} | Acc={acc*100:6.2f}% | F1-Macro={f1:.4f}")
        pd.DataFrame(linhas_is).to_csv(
            PASTA_SAIDA / "generalizacao_intersessao_wp4.csv", index=False, float_format="%.4f"
        )
        plotar_matrizes_confusao(res_is, nomes_classes, sufixo="intersessao")

    # 4. Validacao Inter-Dias (Dia 1 -> Dia 2 para EMPTY e STATIC_WORK)
    dias = sorted(set(j["dia"] for j in janelas))
    if len(dias) >= 2:
        d1, d2 = dias[0], dias[-1]
        j_d1 = [j for j in janelas if j["dia"] == d1 and j["classe_id"] in (0, 1)]
        j_d2 = [j for j in janelas if j["dia"] == d2 and j["classe_id"] in (0, 1)]
        if j_d1 and j_d2 and len(set(j["classe_id"] for j in j_d1)) == 2 and len(set(j["classe_id"] for j in j_d2)) == 2:
            X_d1, y_d1 = montar_matriz(j_d1, NOS)
            X_d2, y_d2 = montar_matriz(j_d2, NOS)
            print(f"\n=== 3) GENERALIZAÇÃO INTER-DIAS (Treino {d1} -> Teste {d2} | EMPTY vs STATIC_WORK) ===")
            linhas_id = []
            for nome, fn in modelos.items():
                clf = fn()
                clf.fit(X_d1, y_d1)
                pred = clf.predict(X_d2)
                acc = accuracy_score(y_d2, pred)
                f1 = f1_score(y_d2, pred, average="macro")
                linhas_id.append({"modelo": nome, "acc_interdias_pct": acc * 100, "f1_macro": f1})
                print(f"  {nome:15s} | Acc={acc*100:6.2f}% | F1-Macro={f1:.4f}")
            pd.DataFrame(linhas_id).to_csv(
                PASTA_SAIDA / "generalizacao_interdias_wp4.csv", index=False, float_format="%.4f"
            )

    # 5. Ganho Espacial Multi-Estatico (1 vs 2 vs 3 ESP32s)
    print(f"\n=== 4) GANHO ESPACIAL MULTI-ESTÁTICO ({melhor_nome}) ===")
    fn_melhor = modelos[melhor_nome]
    configs = [(n,) for n in NOS] + list(combinations(NOS, 2)) + [tuple(NOS)]
    linhas_esp = []
    for cfg in configs:
        X_tr_c, y_tr_c = montar_matriz(j_tr, cfg)
        X_te_c, y_te_c = montar_matriz(j_te, cfg)
        clf_c = fn_melhor()
        clf_c.fit(X_tr_c, y_tr_c)
        pred_c = clf_c.predict(X_te_c)
        acc_c = accuracy_score(y_te_c, pred_c) * 100
        f1_c = f1_score(y_te_c, pred_c, average="macro")
        cv_acc_c, cv_std_c, cv_f1_c = validacao_blocos_temporais(janelas, fn_melhor, cfg, k=5)

        label_cfg = " + ".join(cfg)
        linhas_esp.append({
            "qtd_nos": len(cfg),
            "configuracao": label_cfg,
            "acc_test_pct": acc_c,
            "f1_test": f1_c,
            "cv5_acc_pct": cv_acc_c * 100,
            "cv5_std_pct": cv_std_c * 100,
            "cv5_f1": cv_f1_c,
        })
        print(f"  [{len(cfg)} nó(s)] {label_cfg:24s} | Teste={acc_c:6.2f}% (F1={f1_c:.3f}) | "
              f"CV5={cv_acc_c*100:6.2f}% ± {cv_std_c*100:4.2f}%")

    df_esp = pd.DataFrame(linhas_esp)
    df_esp.to_csv(PASTA_SAIDA / "ganho_espacial_wp4.csv", index=False, float_format="%.4f")
    plotar_ganho_espacial(df_esp, melhor_nome)
    print(f"\nResultados completos salvos em: {PASTA_SAIDA.resolve()}/")


if __name__ == "__main__":
    main()
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
from scipy import stats

# ==============================================================================
# PARÂMETROS CONFIGURÁVEIS DO LABORATÓRIO
# ==============================================================================
ARQUIVO_CSV = "resultados_mpi.csv"
NUCLEOS_FISICOS = 4  # Ajuste para o número de cores físicos reais da máquina (ex.: 4, 6 ou 8)
PALETA_ESTRATEGIAS = {"estatica": "#d95f02", "ciclica": "#1b9e77"}
ROTULOS_ESTRATEGIAS = {"estatica": "Estática (Blocos)", "ciclica": "Cíclica (Intercalada)"}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


# ==============================================================================
# 0. GERADOR DE DADOS DE DEMONSTRAÇÃO (P = 1 a 10)
# ==============================================================================
def gerar_dados_exemplo(caminho_csv="resultados_mpi.csv", seed=42):
    """
    Simula resultados realistas de execuções MPI para P = 1..10:
    - Até NUCLEOS_FISICOS: escalabilidade forte próxima ao ideal.
    - Acima de NUCLEOS_FISICOS: ganho marginal reduzido (Hyper-Threading) e
      penalidade de troca de contexto (oversubscription em P=9 e P=10).
    - Inclui efeito de resto da divisão (N % P != 0) em P=3, 6, 7, 9.
    """
    rng = np.random.default_rng(seed)
    registros = []
    num_sudokus = 5000
    t_base_seq = 6.0  # Tempo base para 5.000 sudokus em 1 núcleo (s)
    fracao_serial = 0.05

    for estrategia in ["estatica", "ciclica"]:
        for np_procs in range(1, 11):
            # Fator de eficiência de hardware (simula saturação após núcleos físicos)
            if np_procs <= NUCLEOS_FISICOS:
                efetivos = float(np_procs)
            elif np_procs <= NUCLEOS_FISICOS * 2:
                # Threads lógicas (HT) rendem ~25% de um núcleo físico
                efetivos = NUCLEOS_FISICOS + 0.25 * (np_procs - NUCLEOS_FISICOS)
            else:
                # Oversubscription real: contenção de CPU reduz rendimento efetivo
                efetivos = (NUCLEOS_FISICOS * 1.25) - 0.12 * (np_procs - NUCLEOS_FISICOS * 2)

            for run_id in range(1, 16):
                t_comm_base = 0.04 * np.log2(np_procs + 1) + (0.008 * np_procs)
                t_comp_ideal = (t_base_seq * (1 - fracao_serial)) / efetivos

                if np_procs == 1:
                    fatores_carga = np.array([1.0])
                elif estrategia == "estatica":
                    fatores_carga = np.linspace(0.76, 1.30, np_procs)
                    # Penalidade extra no último rank quando a divisão não é exata
                    if num_sudokus % np_procs != 0:
                        fatores_carga[-1] *= 1.08
                else:
                    fatores_carga = np.linspace(0.97, 1.03, np_procs)

                for r in range(np_procs):
                    ruido_comm = rng.normal(1.0, 0.07)
                    ruido_comp = rng.normal(1.0, 0.035)

                    t_comm = max(0.01, t_comm_base * ruido_comm)
                    t_comp = max(0.04, t_comp_ideal * fatores_carga[r] * ruido_comp)
                    t_total = t_comm + t_comp

                    registros.append({
                        "estrategia": estrategia,
                        "np": np_procs,
                        "num_sudokus": num_sudokus,
                        "run_id": run_id,
                        "rank": r,
                        "t_comm": round(t_comm, 4),
                        "t_comp": round(t_comp, 4),
                        "t_total": round(t_total, 4),
                    })

    df_sim = pd.DataFrame(registros)
    df_sim.to_csv(caminho_csv, index=False)
    print(f"[INFO] Arquivo de demonstração '{caminho_csv}' gerado ({len(df_sim)} linhas, P=1..10).\n")
    return df_sim


# ==============================================================================
# 1. CARREGAMENTO E AGREGAÇÃO POR EXECUÇÃO (WALL-CLOCK TIME)
# ==============================================================================
if not os.path.exists(ARQUIVO_CSV):
    df_ranks = gerar_dados_exemplo(ARQUIVO_CSV)
else:
    df_ranks = pd.read_csv(ARQUIVO_CSV)

df_runs = (
    df_ranks.groupby(["estrategia", "np", "num_sudokus", "run_id"], as_index=False)
    .agg(
        t_wall=("t_total", "max"),
        t_comm_medio=("t_comm", "mean"),
        t_comp_medio=("t_comp", "mean"),
        t_comp_max=("t_comp", "max"),
    )
)
df_runs["LIF"] = df_runs["t_comp_max"] / df_runs["t_comp_medio"]


# ==============================================================================
# 2. TABELA ESTATÍSTICA DE ESCALABILIDADE (SPEEDUP, EFICIÊNCIA E AMDAHL)
# ==============================================================================
def resumo_escalabilidade(df_subset):
    t1_mediana = df_subset[df_subset["np"] == 1]["t_wall"].median()
    linhas = []

    for np_val, grupo in df_subset.groupby("np"):
        tempos = grupo["t_wall"]
        media = tempos.mean()
        dp = tempos.std(ddof=1)
        mediana = tempos.median()
        iqr = tempos.quantile(0.75) - tempos.quantile(0.25)
        cv = (dp / media) * 100

        n = len(tempos)
        ic95 = stats.t.ppf(0.975, df=n - 1) * (dp / np.sqrt(n))

        speedup = t1_mediana / mediana
        eficiencia = (speedup / np_val) * 100

        if np_val > 1 and speedup > 1:
            fracao_serial = ((1 / speedup) - (1 / np_val)) / (1 - (1 / np_val))
        else:
            fracao_serial = np.nan

        linhas.append({
            "P": np_val,
            "Média (s)": round(media, 3),
            "DP (s)": round(dp, 3),
            "IC 95% (±s)": round(ic95, 3),
            "Mediana (s)": round(mediana, 3),
            "IQR (s)": round(iqr, 3),
            "CV (%)": round(cv, 2),
            "Speedup": round(speedup, 2),
            "Efic. (%)": round(eficiencia, 1),
            "Serial (f)": round(fracao_serial, 3) if not np.isnan(fracao_serial) else "-",
            "LIF": round(grupo["LIF"].mean(), 3),
        })

    return pd.DataFrame(linhas)


for est in ["estatica", "ciclica"]:
    print("=" * 92)
    print(f"TABELA DE ESCALABILIDADE — {ROTULOS_ESTRATEGIAS[est].upper()}")
    print("=" * 92)
    print(resumo_escalabilidade(df_runs[df_runs["estrategia"] == est]).to_string(index=False))
    print()


# ==============================================================================
# 3. TESTE DE HIPÓTESE: DIVISÃO ESTÁTICA vs. CÍCLICA (MANN-WHITNEY U)
# ==============================================================================
print("=" * 92)
print("TESTE DE HIPÓTESE (MANN-WHITNEY U): ESTÁTICA vs. CÍCLICA (P > 1)")
print("=" * 92)

for np_val in sorted(df_runs["np"].unique()):
    if np_val == 1:
        continue
    est = df_runs[(df_runs["estrategia"] == "estatica") & (df_runs["np"] == np_val)]
    cic = df_runs[(df_runs["estrategia"] == "ciclica") & (df_runs["np"] == np_val)]

    u_stat, p_val_tempo = stats.mannwhitneyu(est["t_wall"], cic["t_wall"], alternative="two-sided")
    _, p_val_lif = stats.mannwhitneyu(est["LIF"], cic["LIF"], alternative="two-sided")

    sig = "Sig. (p < 0.05)" if p_val_tempo < 0.05 else "Não sig."
    print(
        f"P={np_val:2d} | Mediana: Est={est['t_wall'].median():.3f}s vs Cic={cic['t_wall'].median():.3f}s | "
        f"p={p_val_tempo:.3e} [{sig}] | LIF: {est['LIF'].mean():.2f} vs {cic['LIF'].mean():.2f} (p={p_val_lif:.3e})"
    )


# ==============================================================================
# 4. VISUALIZAÇÕES CORRIGIDAS (P = 1 a 10)
# ==============================================================================
os.makedirs("graficos_mpi", exist_ok=True)
procs = sorted(df_runs["np"].unique())

legend_handles = [
    Patch(facecolor=PALETA_ESTRATEGIAS["estatica"], edgecolor="#333333", label=ROTULOS_ESTRATEGIAS["estatica"]),
    Patch(facecolor=PALETA_ESTRATEGIAS["ciclica"], edgecolor="#333333", label=ROTULOS_ESTRATEGIAS["ciclica"]),
]

# --- GRÁFICO 1: Boxplot de Estabilidade por Número de Processos ---
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(
    data=df_runs,
    x="np",
    y="t_wall",
    hue="estrategia",
    hue_order=["estatica", "ciclica"],
    palette=PALETA_ESTRATEGIAS,
    ax=ax,
)
ax.set_title("Distribuição do Tempo Total (Wall-Clock) por Número de Processos (P = 1 a 10)")
ax.set_xlabel("Número de Processos MPI (P)")
ax.set_ylabel("Tempo Total de Execução (segundos)")
ax.legend(handles=legend_handles, title="Divisão de Carga", loc="upper right")
fig.savefig("graficos_mpi/1_boxplot_tempo_execucao.png")
plt.close(fig)

# --- GRÁFICO 2: Curva de Speedup Real vs. Ideal (com limite de núcleos físicos) ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(procs, procs, "k--", label="Speedup Ideal (Linear: S = P)", linewidth=1.4, alpha=0.75)

if min(procs) <= NUCLEOS_FISICOS < max(procs):
    ax.axvline(
        NUCLEOS_FISICOS,
        color="#7570b3",
        linestyle=":",
        linewidth=1.8,
        label=f"Limite de Núcleos Físicos (P = {NUCLEOS_FISICOS})",
    )

for est, marcador in [("estatica", "o"), ("ciclica", "s")]:
    sub = df_runs[df_runs["estrategia"] == est]
    t1 = sub[sub["np"] == 1]["t_wall"].median()

    speedups_medios = []
    speedups_ic = []
    for p in procs:
        s_amostras = t1 / sub[sub["np"] == p]["t_wall"]
        speedups_medios.append(s_amostras.mean())
        ic = stats.t.ppf(0.975, df=len(s_amostras) - 1) * (s_amostras.std(ddof=1) / np.sqrt(len(s_amostras)))
        speedups_ic.append(ic)

    ax.errorbar(
        procs,
        speedups_medios,
        yerr=speedups_ic,
        fmt=f"-{marcador}",
        color=PALETA_ESTRATEGIAS[est],
        capsize=4,
        linewidth=2,
        label=ROTULOS_ESTRATEGIAS[est],
    )

ax.set_xticks(procs)
ax.set_title("Escalabilidade Forte: Speedup Real vs. Ideal (com IC 95%)")
ax.set_xlabel("Número de Processos MPI (P)")
ax.set_ylabel("Speedup ($S_P = T_1 / T_P$)")
ax.legend(loc="upper left")
fig.savefig("graficos_mpi/2_curva_speedup.png")
plt.close(fig)

# --- GRÁFICO 3: Decomposição de Custo (Legenda posicionada fora do topo) ---
df_custo = (
    df_runs[df_runs["estrategia"] == "ciclica"]
    .groupby("np", as_index=False)[["t_comp_medio", "t_comm_medio"]]
    .mean()
)
df_custo["total"] = df_custo["t_comp_medio"] + df_custo["t_comm_medio"]
df_custo["pct_comp"] = (df_custo["t_comp_medio"] / df_custo["total"]) * 100
df_custo["pct_comm"] = (df_custo["t_comm_medio"] / df_custo["total"]) * 100

fig, ax = plt.subplots(figsize=(10, 5.2))
x_pos = np.arange(len(df_custo))
ax.bar(x_pos, df_custo["pct_comp"], label="Computação Pura (%)", color="#2b8cbe")
ax.bar(x_pos, df_custo["pct_comm"], bottom=df_custo["pct_comp"], label="Comunicação / Overhead MPI (%)", color="#e34a33")

for i, row in df_custo.iterrows():
    ax.text(i, row["pct_comp"] / 2, f"{row['pct_comp']:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    if row["pct_comm"] >= 5.0:
        ax.text(i, row["pct_comp"] + row["pct_comm"] / 2, f"{row['pct_comm']:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")

ax.set_xticks(x_pos)
ax.set_xticklabels([f"P={p}" for p in df_custo["np"]])
ax.set_ylim(0, 102)
ax.set_ylabel("Proporção do Tempo Total (%)")
ax.set_title("Decomposição Percentual: Computação vs. Comunicação MPI", pad=32)
ax.legend(bbox_to_anchor=(0.5, 1.08), loc="center", ncol=2, frameon=True)
fig.savefig("graficos_mpi/3_decomposicao_custo.png")
plt.close(fig)

# --- GRÁFICO 4: Balanceamento de Carga por Rank (Maior P avaliado) ---
p_alvo = max(procs)
df_rank_comp = (
    df_ranks[df_ranks["np"] == p_alvo]
    .groupby(["estrategia", "rank"], as_index=False)["t_comp"]
    .mean()
)

fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(
    data=df_rank_comp,
    x="rank",
    y="t_comp",
    hue="estrategia",
    hue_order=["estatica", "ciclica"],
    palette=PALETA_ESTRATEGIAS,
    ax=ax,
)
ax.set_title(f"Comparação de Balanceamento de Carga por Processo (P = {p_alvo})")
ax.set_xlabel("Identificador do Processo (Rank MPI)")
ax.set_ylabel("Tempo Médio de Computação (segundos)")
ax.legend(handles=legend_handles, title="Estratégia", loc="upper left")
fig.savefig("graficos_mpi/4_balanceamento_por_rank.png")
plt.close(fig)

#print("\n[SUCESSO] Gráficos atualizados e salvos na pasta 'graficos_mpi/'.")


# ==============================================================================
# 5. GRÁFICOS COMPLEMENTARES (EFICIÊNCIA, IDLE HEATMAP, AMDAHL E GANHO %)
# ==============================================================================

# --- GRÁFICO 5: Curva de Eficiência Paralela (%) ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.axhline(100, color="k", linestyle="--", linewidth=1.2, alpha=0.7, label="Eficiência Ideal (100%)")
if min(procs) <= NUCLEOS_FISICOS < max(procs):
    ax.axvline(NUCLEOS_FISICOS, color="#7570b3", linestyle=":", linewidth=1.8,
               label=f"Limite de Núcleos Físicos (P = {NUCLEOS_FISICOS})")

for est, marcador in [("estatica", "o"), ("ciclica", "s")]:
    sub = df_runs[df_runs["estrategia"] == est]
    t1 = sub[sub["np"] == 1]["t_wall"].median()
    efic_medias, efic_ic = [], []
    for p in procs:
        e_amostras = ((t1 / sub[sub["np"] == p]["t_wall"]) / p) * 100
        efic_medias.append(e_amostras.mean())
        ic = stats.t.ppf(0.975, df=len(e_amostras) - 1) * (e_amostras.std(ddof=1) / np.sqrt(len(e_amostras)))
        efic_ic.append(ic)

    ax.errorbar(procs, efic_medias, yerr=efic_ic, fmt=f"-{marcador}",
                color=PALETA_ESTRATEGIAS[est], capsize=4, linewidth=2, label=ROTULOS_ESTRATEGIAS[est])

ax.set_xticks(procs)
ax.set_ylim(0, 115)
ax.set_title("Eficiência Paralela ($E_P = S_P / P$) por Número de Processos")
ax.set_xlabel("Número de Processos MPI (P)")
ax.set_ylabel("Eficiência Paralela (%)")
ax.legend(loc="lower left")
fig.savefig("graficos_mpi/5_eficiencia_paralela.png")
plt.close(fig)

# --- GRÁFICO 6: Heatmap de Tempo Ocioso (Idle Time) por Rank e P ---
df_idle = df_ranks[df_ranks["np"] > 1].copy()
df_idle["t_comp_max_run"] = df_idle.groupby(["estrategia", "np", "run_id"])["t_comp"].transform("max")
df_idle["idle_time"] = df_idle["t_comp_max_run"] - df_idle["t_comp"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
vmax_idle = df_idle.groupby(["estrategia", "np", "rank"])["idle_time"].mean().max()

for idx, est in enumerate(["estatica", "ciclica"]):
    piv = (
        df_idle[df_idle["estrategia"] == est]
        .groupby(["np", "rank"])["idle_time"]
        .mean()
        .unstack()
    )
    sns.heatmap(
        piv, annot=True, fmt=".2f", cmap="YlOrRd", vmin=0, vmax=vmax_idle,
        cbar=(idx == 1), cbar_kws={"label": "Tempo Ocioso Médio (s)"}, ax=axes[idx]
    )
    axes[idx].set_title(f"Ociosidade na Barreira — {ROTULOS_ESTRATEGIAS[est]}")
    axes[idx].set_xlabel("Identificador do Processo (Rank MPI)")
    axes[idx].set_ylabel("Número de Processos (P)" if idx == 0 else "")

fig.suptitle("Tempo Médio Ocioso Esperando o Processo Mais Lento (Straggler)", y=1.02)
fig.savefig("graficos_mpi/6_heatmap_ociosidade.png")
plt.close(fig)

# --- GRÁFICO 7: Fração Serial Efetiva de Amdahl (f) ---
fig, ax = plt.subplots(figsize=(10, 4.8))
procs_gt1 = [p for p in procs if p > 1]

for est, marcador in [("estatica", "o"), ("ciclica", "s")]:
    sub = df_runs[df_runs["estrategia"] == est]
    t1 = sub[sub["np"] == 1]["t_wall"].median()
    f_vals = []
    for p in procs_gt1:
        sp = t1 / sub[sub["np"] == p]["t_wall"].median()
        f_est = ((1 / sp) - (1 / p)) / (1 - (1 / p))
        f_vals.append(max(0, f_est) * 100)

    ax.plot(procs_gt1, f_vals, f"-{marcador}", color=PALETA_ESTRATEGIAS[est],
            linewidth=2, label=ROTULOS_ESTRATEGIAS[est])

ax.set_xticks(procs_gt1)
ax.set_title("Fração Serial Efetiva Estimada pela Lei de Amdahl ($f$)")
ax.set_xlabel("Número de Processos MPI (P)")
ax.set_ylabel("Fração Serial Efetiva (%)")
ax.legend()
fig.savefig("graficos_mpi/7_fracao_serial_amdahl.png")
plt.close(fig)

# --- GRÁFICO 8: Ganho Percentual Relativo da Estratégia Cíclica sobre a Estática ---
ganhos = []
for p in procs_gt1:
    t_est = df_runs[(df_runs["estrategia"] == "estatica") & (df_runs["np"] == p)]["t_wall"].median()
    t_cic = df_runs[(df_runs["estrategia"] == "ciclica") & (df_runs["np"] == p)]["t_wall"].median()
    ganho_pct = ((t_est - t_cic) / t_est) * 100
    ganhos.append(ganho_pct)

fig, ax = plt.subplots(figsize=(10, 4.5))
bars = ax.bar([str(p) for p in procs_gt1], ganhos, color="#1b9e77", edgecolor="#333333")
ax.axhline(0, color="k", linewidth=1)
for bar, g in zip(bars, ganhos):
    ax.text(bar.get_x() + bar.get_width() / 2, g + 0.5, f"{g:.1f}%",
            ha="center", va="bottom", fontweight="bold", fontsize=9)

ax.set_ylim(0, max(ganhos) * 1.18)
ax.set_title("Redução Percentual no Tempo Total: Distribuição Cíclica vs. Estática")
ax.set_xlabel("Número de Processos MPI (P)")
ax.set_ylabel("Ganho de Desempenho (%)")
fig.savefig("graficos_mpi/8_ganho_relativo_ciclica.png")
plt.close(fig)

print("[SUCESSO] Gráficos 5 a 8 salvos na pasta 'graficos_mpi/'.")

from mpi4py import MPI
import os
import urllib.request
import zipfile
import time
import numpy as np

# ==========================================
# CONFIGURAÇÃO: Quantidade de Sudokus
# ==========================================
NUM_SUDOKUS = 1000

# Inicialização do ambiente MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()  # Identificador do processo atual (0 é o mestre)
size = comm.Get_size()  # Número total de processos rodando


def obter_linhas_sudoku():
    extract_dir = os.path.expanduser("~/Downloads")
    os.makedirs(extract_dir, exist_ok=True)
    zip_path = os.path.join(extract_dir, "sudoku.zip")
    csv_path = os.path.join(extract_dir, "sudoku.csv")
    url = "https://www.kaggle.com/api/v1/datasets/download/bryanpark/sudoku"

    conteudo = None
    if rank == 0:
        if not os.path.exists(csv_path):
            print(f"Baixando dataset para {zip_path}...")
            urllib.request.urlretrieve(url, zip_path)
            print("Download concluído!")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_dir)
            print(f"Arquivo extraído para {csv_path}")

        print(f"Lendo dados de {csv_path}...")
        with open(csv_path, "r", encoding="utf-8") as f:
            conteudo = f.read().splitlines()

    # O processo 0 transmite o conteúdo lido para todos os outros processos
    conteudo = comm.bcast(conteudo, root=0)
    return conteudo


# 1. Carrega os dados de forma coordenada
content = obter_linhas_sudoku()

# 2. Processa os N primeiros sudokus
linhas = content[1 : NUM_SUDOKUS + 1]

quizzes = np.zeros((NUM_SUDOKUS, 81), dtype=np.int32)
solutions = np.zeros((NUM_SUDOKUS, 81), dtype=np.int32)

for i, line in enumerate(linhas):
    quiz, solution = line.split(",")
    for j, (q, s) in enumerate(zip(quiz, solution)):
        quizzes[i, j] = int(q)
        solutions[i, j] = int(s)

quizzes = quizzes.reshape((-1, 9, 9))
solutions = solutions.reshape((-1, 9, 9))


# 3. Algoritmo de Backtracking para resolver o Sudoku
def eh_valido(tabuleiro, lin, col, num):
    if num in tabuleiro[lin, :] or num in tabuleiro[:, col]:
        return False
    inicio_lin, inicio_col = 3 * (lin // 3), 3 * (col // 3)
    if num in tabuleiro[inicio_lin : inicio_lin + 3, inicio_col : inicio_col + 3]:
        return False
    return True


def resolver_sudoku(tabuleiro):
    vazios = np.argwhere(tabuleiro == 0)
    if len(vazios) == 0:
        return True

    lin, col = vazios[0]
    for num in range(1, 10):
        if eh_valido(tabuleiro, lin, col, num):
            tabuleiro[lin, col] = num
            if resolver_sudoku(tabuleiro):
                return True
            tabuleiro[lin, col] = 0
    return False


# 4. Divisão da carga de trabalho entre os processos (Chunking)
chunk_size = NUM_SUDOKUS // size
inicio = rank * chunk_size
# O último processo pega o restante caso não seja uma divisão exata
fim = NUM_SUDOKUS if rank == size - 1 else (rank + 1) * chunk_size

if rank == 0:
    print("\n" + "=" * 45)
    print(f" RESOLVENDO OS {NUM_SUDOKUS} SUDOKUS DISTRIBUÍDOS EM {size} PROCESSOS")
    print("=" * 45)
    tempo_inicio = time.perf_counter()
else:
    tempo_inicio = 0

# Sincroniza o início da medição de tempo
tempo_inicio = comm.bcast(tempo_inicio, root=0)

corretos_locais = 0
resultados_locais = []

for idx in range(inicio, fim):
    tabuleiro = quizzes[idx].copy()
    solucao_esperada = solutions[idx]

    if resolver_sudoku(tabuleiro):
        correto = np.array_equal(tabuleiro, solucao_esperada)
        if correto:
            corretos_locais += 1
        resultados_locais.append((idx + 1, True, correto, tabuleiro))
    else:
        resultados_locais.append((idx + 1, False, False, None))

# Coleta os resultados de todos os processos no processo mestre (Rank 0)
todos_resultados = comm.gather(resultados_locais, root=0)
total_corretos_global = comm.reduce(corretos_locais, op=MPI.SUM, root=0)

# O processo 0 exibe o relatório final
if rank == 0:
    tempo_fim = time.perf_counter()
    tempo_decorrido = tempo_fim - tempo_inicio

    # Imprime alguns exemplos do resultado consolidado
    for lote in todos_resultados:
        for idx, resolvido, correto, tab in lote:
            if resolvido:
                status = "CORRETO" if correto else "INCORRETO"
                if idx <= 3 or idx == NUM_SUDOKUS:  # Exibe amostra
                    print(f"Sudoku #{idx:04d}: Resolvido! [{status}]")
            else:
                print(f"Sudoku #{idx:04d}: Não foi possível resolver.")

    print("\n" + "=" * 45)
    print(f"Total de Sudokus Corretos: {total_corretos_global}/{NUM_SUDOKUS}")
    print(f"Tempo total decorrido (Distribuído): {tempo_decorrido:.2f} segundos")
    print("=" * 45)

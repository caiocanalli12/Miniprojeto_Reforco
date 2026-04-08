import numpy as np
import time
import os
import matplotlib.pyplot as plt

# 1. Criar o mapa (4x4)
mapa = [
    [0, 0, 0, 0],
    [0, 1, 0, 1],
    [0, 0, 0, 1],
    [1, 0, 0, 2]
]

# 2. Configurações do Q-Learning
q_table = np.zeros((16, 4)) 
alpha = 0.1    # Taxa de aprendizado
gamma = 0.9    # Importância do futuro
epsilon = 0.2  # Exploração (20% de chance de agir aleatoriamente)

historico_passos = []
total_passos_treino = 0

def get_state(row, col):
    return row * 4 + col

def reset():
    return 0, 0

# 3. Treinamento
print("Treinando o agente no labirinto...")
for episode in range(1000):
    r, c = reset()
    done = False
    passos_neste_episodio = 0

    while not done:
        state = get_state(r, c)
        
        if np.random.uniform(0, 1) < epsilon:
            action = np.random.randint(0, 4)
        else:
            action = np.argmax(q_table[state])
            
        new_r, new_c = r, c
        if action == 0 and r > 0: new_r -= 1 # Cima
        if action == 1 and r < 3: new_r += 1 # Baixo
        if action == 2 and c > 0: new_c -= 1 # Esq
        if action == 3 and c < 3: new_c += 1 # Dir
        
        new_state = get_state(new_r, new_c)
        conteudo = mapa[new_r][new_c]
        
        if conteudo == 2: # Ganhou
            reward = 1
            done = True
        elif conteudo == 1: # Buraco
            reward = -1
            done = True
        else: # Caminho comum
            reward = -0.01
            done = False
            
        q_table[state, action] += alpha * (reward + gamma * np.max(q_table[new_state]) - q_table[state, action])
        r, c = new_r, new_c
        passos_neste_episodio += 1
        total_passos_treino += 1

    historico_passos.append(passos_neste_episodio)

print("Treino concluído!")

# --- NOVO: Geração do Gráfico de Aprendizado ---
def plotar_aprendizado(historico):
    plt.figure(figsize=(10, 5))
    # Passos brutos (pontos cinzas para não poluir)
    plt.plot(historico, alpha=0.3, color='gray', label='Passos por Episódio')
    
    # Média móvel (suaviza o gráfico para ver a tendência)
    janela = 50
    media_movel = np.convolve(historico, np.ones(janela)/janela, mode='valid')
    plt.plot(range(janela-1, len(historico)), media_movel, color='blue', linewidth=2, label=f'Média Móvel ({janela} ep.)')
    
    plt.title('Evolução do Aprendizado (Q-Learning)')
    plt.xlabel('Episódio')
    plt.ylabel('Número de Passos')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()

# Chama a função do gráfico


# 4. Demonstração Visual (Opcional - pode ser mantida ou removida)
print("Veja o agente jogando (Política Final):")
time.sleep(2)
r, c = reset()
done = False
while not done:
    os.system('cls' if os.name == 'nt' else 'clear')
    for i in range(4):
        linha_str = ""
        for j in range(4):
            if i == r and j == c: linha_str += " 🤖 "
            elif mapa[i][j] == 1: linha_str += " 🕳️ "
            elif mapa[i][j] == 2: linha_str += " 🚩 "
            else: linha_str += " ⬜ "
        print(linha_str)
    
    state = get_state(r, c)
    action = np.argmax(q_table[state])
    
    if action == 0 and r > 0: r -= 1
    elif action == 1 and r < 3: r += 1
    elif action == 2 and c > 0: c -= 1
    elif action == 3 and c < 3: c += 1
    
    if mapa[r][c] != 0: done = True
    time.sleep(0.5)


plotar_aprendizado(historico_passos)
print(f"\nTotal de movimentos no treino: {total_passos_treino}")
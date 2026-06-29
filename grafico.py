import re
import matplotlib.pyplot as plt
import pandas as pd

def plot_reward_from_log(file_path):
    timesteps = []
    rewards = []
    
    current_reward = None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            # Adicionámos o 'e', 'E' e '+' à lista de caracteres permitidos
            rew_match = re.search(r'ep_rew_mean\s*\|\s*([-\d\.eE\+]+)', line)
            if rew_match:
                current_reward = float(rew_match.group(1))
                
            ts_match = re.search(r'total_timesteps\s*\|\s*(\d+)', line)
            
            if ts_match and current_reward is not None:
                timesteps.append(int(ts_match.group(1)))
                rewards.append(current_reward)
                current_reward = None

    if not timesteps:
        print("Não foram encontrados dados no log!")
        return

    # Ordenar os dados consoante os timesteps (eixo X)
    dados_ordenados = sorted(zip(timesteps, rewards))
    timesteps_ordenados, rewards_ordenados = zip(*dados_ordenados)

    # Colocar num DataFrame do Pandas para facilitar o cálculo da suavização
    df = pd.DataFrame({'timesteps': timesteps_ordenados, 'rewards': rewards_ordenados})
    
    # Definir o tamanho da janela de suavização (ex: média dos últimos 10 registos)
    # Podes aumentar este número (ex: 20 ou 50) se quiseres a linha ainda mais suave
    window_size = max(5, len(df) // 20) 
    df['smoothed_rewards'] = df['rewards'].rolling(window=window_size, min_periods=1).mean()

    # Desenhar o gráfico
    plt.figure(figsize=(10, 6))
    
    # 1. Linha do ruído original (azul claro e meio transparente)
    plt.plot(df['timesteps'], df['rewards'], linestyle='-', color='lightblue', alpha=0.4, label='Reward Original (Ruidosa)')
    
    # 2. Linha da tendência suavizada (azul escuro e mais grossa)
    plt.plot(df['timesteps'], df['smoothed_rewards'], linestyle='-', color='blue', linewidth=2, label=f'Tendência Suavizada (Janela={window_size})')
    
    plt.title('Evolução da Função de Reward ao Longo do Tempo')
    plt.xlabel('Total Timesteps')
    plt.ylabel('Média da Reward (Episódio)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    
    plt.savefig('grafico_reward_suavizado.png')
    print("Gráfico guardado como 'grafico_reward_suavizado.png'")

# Executa para o teu ficheiro
nome_do_ficheiro = 'slurm_punch_3150.out'
plot_reward_from_log(nome_do_ficheiro)
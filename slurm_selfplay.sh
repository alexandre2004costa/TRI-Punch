#!/bin/bash
#SBATCH --job-name=Punch_SelfPlay
#SBATCH -p normal                  # Partição permitida
#SBATCH --qos=gpu_batch            # Qualidade de serviço para batch com GPU
#SBATCH --gres=gpu:1               # 1 GPU L40S é o ideal para Stable Baselines 3
#SBATCH --cpus-per-task=64         # Usar 64 cores do teu Xeon Gold para simulações super rápidas
#SBATCH --mem=64G                  # Memória reforçada para suportar 64 ambientes paralelos
#SBATCH --time=12:00:00            # Limite seguro logo abaixo das 16h permitidas
#SBATCH --output=slurm_punch_%j.out

# 1. Ativar o Conda de forma segura no SLURM
eval "$(~/miniconda3/bin/conda shell.bash hook)"
conda activate tese_chips

# 2. Configurações da Evolução (Modo Overnight)
GERACOES=200                 # Aumentado para preencher as 16 horas
TIMESTEPS=2000000            # 2 Milhões de passos por geração
ENVS=64                      # Igual ao cpus-per-task para máxima eficiência

mkdir -p models

echo "====================================================="
echo " INICIANDO EVOLUÇÃO MULTI-AGENT OVERNIGHT"
echo " Limite de tempo: 15h 45m"
echo "====================================================="
echo "Nó: $(hostname)"
echo "Processador: $(uname -a)"
echo "Placa Gráfica alocada:"
nvidia-smi

for i in $(seq 1 $GERACOES); do
    echo "====================================================="
    echo " COMBATE GERAÇÃO $i de $GERACOES"
    echo "====================================================="
    
    # Executar o treino
    python train_punch_rl.py \
        --multi-agent \
        --defense-mode \
        --total-timesteps $TIMESTEPS \
        --num-envs $ENVS

    # Fazer backup histórico desta geração
    cp models/different_targets.zip "models/gen_${i}.zip"
    
    echo "Geração $i concluída e guardada como gen_${i}.zip!"
    echo "A descansar 5 segundos antes do próximo combate..."
    sleep 5
done

echo "Treino overnight finalizado com sucesso! O ringue está fechado."
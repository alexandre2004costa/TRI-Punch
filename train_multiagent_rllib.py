import argparse
import os
import ray
import torch
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.tune.registry import register_env
from pettingzoo_punch_env import PunchMultiAgentEnv

# Forçar o PyTorch a não fragmentar micro-cálculos em 28 threads
# Isto acelera o treino em CPU drasticamente!
torch.set_num_threads(4) 

def parse_args():
    parser = argparse.ArgumentParser(description="Treino Multi-Agente Otimizado para 28 Cores")
    parser.add_argument('--kamikaze', action='store_true', help='Faz o alvo perseguir o peito do robô')
    parser.add_argument('--defense-mode', action='store_true', help='Ativa penalizações de dano')
    parser.add_argument('--target-speed-factor', type=float, default=0.0, help='Velocidade do alvo')
    parser.add_argument('--total-timesteps', type=int, default=5000000, help='Total de timesteps')
    # Subimos o padrão para 14 workers já que a máquina aguenta a brincar
    parser.add_argument('--num-envs', type=int, default=14, help='Número de workers em paralelo')
    return parser.parse_args()

def env_creator(config):
    env = PunchMultiAgentEnv(
        episode_steps=180,
        control_mode="arm-wheels",
        defense_mode=config.get("defense_mode", False),
        kamikaze=config.get("kamikaze", False),
        target_speed_factor=config.get("target_speed_factor", 0.0)
    )
    return ParallelPettingZooEnv(env)

if __name__ == "__main__":
    args = parse_args()
    
    # Inicializa o Ray a dizer quantos CPUs ele pode usar no total
    ray.init(num_cpus=24)

    env_name = "punch_multi_env"
    register_env(env_name, env_creator)

    config = (
        PPOConfig()
        .environment(
            env=env_name,
            env_config={
                "defense_mode": args.defense_mode,
                "kamikaze": args.kamikaze,
                "target_speed_factor": args.target_speed_factor
            }
        )
        .framework("torch")
        .env_runners(
            num_env_runners=args.num_envs,       # Criar muitos workers em paralelo
            num_envs_per_env_runner=1            # 1 ambiente por worker é mais limpo
        )
        .multi_agent(
            policies={"shared_policy"},
            policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy"
        )
        .training(
            train_batch_size=8000,               
            minibatch_size=512,                  # <-- Só tens de mudar de sgd_minibatch_size para minibatch_size
            num_epochs=10,                       
            lr=3e-4,
            gamma=0.99,
        )
    )

    config.api_stack(
        enable_rl_module_and_learner=False,
        enable_env_runner_and_connector_v2=False
    )

    algo = config.build()

    print(f"A iniciar o treino numa máquina de {os.cpu_count()} cores com {args.num_envs} workers...")
    
    # Ajuste do cálculo de iterações para o novo train_batch_size de 8000
    iterations = args.total_timesteps // 8000 
    
    for i in range(iterations):
        result = algo.train()
        
        try:
            max_rew = result['env_runners']['policy_reward_max']['shared_policy']
            min_rew = result['env_runners']['policy_reward_min']['shared_policy']
        except KeyError:
            max_rew, min_rew = 0.0, 0.0
            
        print(f"Iteração: {i+1}/{iterations} | Solicitado: 0.0 (Soma Zero) | Melhor Agente: {max_rew:.1f} | Pior Agente: {min_rew:.1f}")
        
        if (i + 1) % 10 == 0:
            checkpoint_dir = algo.save(checkpoint_dir="./models/multi_agent_checkpoints")
            print(f"Checkpoint guardado em {checkpoint_dir}")
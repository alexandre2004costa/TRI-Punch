import argparse
import time
from pathlib import Path

import ray
import mujoco.viewer
from ray.rllib.algorithms.ppo import PPO
from ray.tune.registry import register_env
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

# Importa o teu ambiente
from pettingzoo_punch_env import PunchMultiAgentEnv

def env_creator(config):
    env = PunchMultiAgentEnv(
        episode_steps=180,
        control_mode="arm-wheels",
        defense_mode=True,
        kamikaze=False
    )
    return ParallelPettingZooEnv(env)

def find_mujoco_objects(env):
    """Procura os objetos 'model' e 'data' do MuJoCo dentro do ambiente de forma inteligente."""
    # 1. Tenta procurar nas camadas e wrappers comuns (.unwrapped, .env, etc.)
    for obj in [env, getattr(env, "unwrapped", None), getattr(env, "env", None)]:
        if obj and hasattr(obj, "model") and hasattr(obj, "data"):
            return obj.model, obj.data
            
    # 2. Procura recursivamente descendo pelos atributos internos (ex: self.env ou self._env)
    current = env
    while current:
        if hasattr(current, "model") and hasattr(current, "data"):
            return current.model, current.data
        if hasattr(current, "env"):
            current = current.env
        elif hasattr(current, "_env"):
            current = current._env
        else:
            break
            
    # 3. Último recurso: inspeciona todos os atributos do objeto para ver se algum contém o modelo
    for attr_name in dir(env):
        try:
            attr = getattr(env, attr_name)
            if hasattr(attr, "model") and hasattr(attr, "data"):
                return attr.model, attr.data
        except:
            pass
            
    raise AttributeError(
        "Não foi possível encontrar os objetos 'model' e 'data' do MuJoCo no teu ambiente. "
        "Verifica como estruturaste o PunchMultiAgentEnv."
    )

def main():
    parser = argparse.ArgumentParser(description="Visualizador de RLlib Multi-Agente")
    parser.add_argument(
        "checkpoint", 
        type=str, 
        help="Caminho para a pasta do checkpoint"
    )
    args = parser.parse_args()

    # Inicia o Ray normalmente para inferência
    ray.init(ignore_reinit_error=True)

    # O Ray precisa de saber reconstruir o ambiente para carregar a rede
    register_env("punch_multi_env", env_creator)

    # Converte para caminho absoluto para o PyArrow não se engasgar
    checkpoint_abs = str(Path(args.checkpoint).resolve())

    print(f"A carregar modelo de: {checkpoint_abs}...")
    algo = PPO.from_checkpoint(checkpoint_abs)

    # Cria o ambiente multi-agente
    env = PunchMultiAgentEnv(episode_steps=180, control_mode="arm-wheels", defense_mode=True)
    obs, info = env.reset()

    # NOVO: Lê os nomes exatos dos agentes a partir da observação inicial
    agentes = list(obs.keys())
    print(f"Agentes detetados no ambiente: {agentes}")

    # Usa a nova função mágica para extrair o model e data independentemente de onde estejam escondidos
    model, data = find_mujoco_objects(env)

    print("\nA abrir o MuJoCo Viewer... Pressiona ESC para sair.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            # Pede as ações à política para CADA agente dinamicamente
            actions = {}
            for agente in agentes:
                actions[agente] = algo.compute_single_action(obs[agente], policy_id="shared_policy")

            obs, rewards, terminations, truncations, infos = env.step(actions)
            viewer.sync()

            # Verifica se o episódio acabou (basta olhar para o primeiro agente)
            if terminations[agentes[0]] or truncations[agentes[0]]:
                obs, info = env.reset()

            elapsed = time.time() - step_start
            if elapsed < 0.02:
                time.sleep(0.02 - elapsed)

if __name__ == "__main__":
    main()
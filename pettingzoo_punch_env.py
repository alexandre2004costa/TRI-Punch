import functools
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv
from punch_env2 import PunchArmEnv

class PunchMultiAgentEnv(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "punch_multi_v0"}

    def __init__(self, **kwargs):
        super().__init__()
        # Forçamos a flag multi_agent para garantir que carrega o humanoid_punch_multi.xml
        kwargs["multi_agent"] = True
        self.env = PunchArmEnv(**kwargs)
        
        # Definimos os nossos dois agentes
        self.possible_agents = ["hero_0", "opponent_0"]
        self.agents = self.possible_agents[:]

        # O espaço de observação e ação é simétrico para ambos (baseado no teu env original)
        self.action_spaces = {agent: self.env.action_space for agent in self.possible_agents}
        self.observation_spaces = {agent: self.env.observation_space for agent in self.possible_agents}

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self.observation_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        obs, info = self.env.reset(seed=seed, options=options)
        
        # O teu env atual devolve apenas 1 observação. 
        # NOTA: Terás de alterar o `punch_env.py` para devolver as observações de ambos, 
        # ou construí-la aqui usando os IDs do modelo para o adversário.
        # Exemplo simulado de retorno:
        observations = {
            "hero_0": obs, # Observação do teu robô principal
            "opponent_0": obs # Idealmente, buscar self.env._get_opponent_obs()
        }
        infos = {agent: info for agent in self.agents}
        
        return observations, infos

    def step(self, actions):
        """
        Recebe um dicionário com as ações de ambos os robôs.
        """
        if not actions:
            return {}, {}, {}, {}, {}

        # 1. Extrair ações
        hero_action = actions.get("hero_0")
        opp_action = actions.get("opponent_0")

        # 2. Aplicar as ações no MuJoCo
        # ATENÇÃO: Terás de alterar a função step do teu PunchArmEnv original
        # para não usar o "self.opponent_policy" e em vez disso usar a "opp_action"
        obs, reward, terminated, truncated, info = self.env.step_multi(hero_action, opp_action)

        # 3. Mapear resultados para o formato do PettingZoo
        observations = {
            "hero_0": obs["hero"],
            "opponent_0": obs["opponent"]
        }
        
        # Recompensas (podes definir zero sum: recompensa de um é a penalização de outro)
        rewards = {
            "hero_0": reward["hero"],
            "opponent_0": reward["opponent"]
        }

        terminations = {agent: terminated for agent in self.agents}
        truncations = {agent: truncated for agent in self.agents}
        infos = {agent: info for agent in self.agents}

        # Remover agentes que terminaram
        if terminated or truncated:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
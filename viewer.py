# viewer.py
import os
import time
import torch
from env_wrapper import FlappyEnv
from rl_agent import DQNAgent

# =========================
# CONFIG
# =========================
CHECKPOINT_PATH = "checkpoints/dqn_flappy_best.pt"  
MAX_EPISODES    = 100                           # intentos máximos
MAX_STEPS       = 5000                         # pasos por episodio
OBJETIVO_SCORE  = 50                         # score real (tuberías) para detener
RENDER_SLEEP    = 1/60                         # velocidad de render

CFG_FOR_VIEW = {
    "lr": 1e-3,
    "gamma": 0.99,
    "eps_start": 0.0,   
    "eps_end": 0.0,     
    "eps_decay": 1.0,   
    "batch": 64,
    "target_sync": 1000,
    "replay": 50000,
    "llm_model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
}

def load_agent(env):
    """Crea el agente y carga los pesos del checkpoint."""
    agent = DQNAgent(env.state_dim, env.n_actions, CFG_FOR_VIEW)
    agent.eps_start = 0.0
    agent.eps_end = 0.0
    agent.eps_decay_steps = 1  

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"[AVISO] No se encontró el checkpoint en: {CHECKPOINT_PATH}")
        print("         Verifica la ruta o guarda un checkpoint con:")
        print("         torch.save(agent.q.state_dict(), 'checkpoints/dqn_flappy.pt')")
        return agent  

    state_dict = torch.load(CHECKPOINT_PATH, map_location=agent.device)
    agent.q.load_state_dict(state_dict)
    agent.qt.load_state_dict(state_dict)  
    agent.q.eval()
    agent.qt.eval()
    print(f"[OK] Checkpoint cargado: {CHECKPOINT_PATH}")
    return agent

def jugar_episodio(env, agent, max_steps=5000, render=True):
    """Juega un episodio con el agente cargado (greedy). Devuelve (reward_total, score_real, steps)."""
    s = env.reset()
    done = False
    steps = 0
    reward_total = 0.0

    start_score = env.game.getScore() if hasattr(env, "game") else 0

    while not done and steps < max_steps:
        a = agent.act(s)  
        s, r, done, _ = env.step(a)
        reward_total += r
        steps += 1
        if render and RENDER_SLEEP:
            time.sleep(RENDER_SLEEP)

    end_score = env.game.getScore() if hasattr(env, "game") else start_score
    score_real = end_score - start_score
    return reward_total, score_real, steps

if __name__ == "__main__":
    env = FlappyEnv(display_screen=True)
    agent = load_agent(env)

    mejor_reward = float("-inf")
    mejor_score  = float("-inf")

    for ep in range(1, MAX_EPISODES + 1):
        print(f"\nEpisodio {ep}/{MAX_EPISODES}")
        reward_total, score_real, steps = jugar_episodio(env, agent, max_steps=MAX_STEPS, render=True)

        mejor_reward = max(mejor_reward, reward_total)
        mejor_score  = max(mejor_score, score_real)

        print(f"  -> Reward total: {reward_total:.2f} | Score real (tuberías): {score_real} | Steps: {steps}")
        print(f"  -> Mejores: reward={mejor_reward:.2f}, score={mejor_score}")

        if score_real >= OBJETIVO_SCORE:
            print(f"\n¡Objetivo alcanzado! Score real ≥ {OBJETIVO_SCORE}")
            break

    print("\nReproducción finalizada.")

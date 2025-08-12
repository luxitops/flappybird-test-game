import os
import csv
import time
import math
import yaml
import torch
import argparse
from collections import deque

from env_wrapper import FlappyEnv
from rl_agent import DQNAgent
from coach_llm import build_llm, suggest_hyperparams

DEFAULT_CFG = {
    "lr": 1e-3,
    "gamma": 0.99,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_steps": 200000,
    "batch": 64,
    "target_sync": 1000,
    "replay": 100000,
    "learn_starts": 10000,
    "train_freq": 4,
    "max_grad_norm": 10.0,
    "llm_model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
}

def load_config(path: str | None) -> dict:
    cfg = {}
    if path and os.path.exists(path):
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
    for k, v in DEFAULT_CFG.items():
        cfg.setdefault(k, v)
    return cfg

def save_config(cfg, path):
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def save_checkpoint(agent: DQNAgent, path: str):
    ensure_dir(os.path.dirname(path) or ".")
    torch.save(agent.q.state_dict(), path)

def train(args):
    cfg = load_config(args.config)
    env = FlappyEnv(display_screen=False, action_repeat=2, frame_stack=4)
    agent = DQNAgent(env.state_dim, env.n_actions, cfg)

    llm = build_llm(cfg["llm_model"])

    ensure_dir(args.checkpoint_dir)
    ensure_dir(args.runs_dir)
    log_path = os.path.join(args.runs_dir, "train_log.csv")
    new_log_file = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline="", encoding="utf-8")
    log_w = csv.writer(log_f)
    if new_log_file:
        log_w.writerow(["episode", "reward", "score_real", "steps", "epsilon", "loss_avg", "timestamp"])

    best_ma_reward = -1e9
    recent_rewards = deque(maxlen=args.ma_window)
    recent_losses = deque(maxlen=args.ma_window)

    for ep in range(1, args.episodes + 1):
        s = env.reset()
        done = False
        total_reward = 0.0
        ep_losses = []
        steps = 0
        start_score = env.score()

        while not done and steps < args.max_steps:
            a = agent.act(s)
            sn, r, done, _ = env.step(a)
            agent.remember(s, a, r, sn, float(done))
            loss = agent.learn()
            if loss:
                ep_losses.append(loss)
            s = sn
            total_reward += r
            steps += 1

        score_real = env.score() - start_score
        loss_avg = sum(ep_losses)/len(ep_losses) if ep_losses else math.nan

        recent_rewards.append(total_reward)
        if not math.isnan(loss_avg):
            recent_losses.append(loss_avg)

        log_w.writerow([ep, f"{total_reward:.6f}", int(score_real), steps, f"{agent.eps:.6f}", f"{loss_avg:.6f}", int(time.time())])
        if ep % 10 == 0:
            log_f.flush()

        # Guardado regular
        if args.save_every and ep % args.save_every == 0:
            save_checkpoint(agent, os.path.join(args.checkpoint_dir, f"dqn_flappy_ep{ep}.pt"))
            save_checkpoint(agent, os.path.join(args.checkpoint_dir, "dqn_flappy_latest.pt"))

        # Mejor modelo por media móvil
        if len(recent_rewards) == args.ma_window:
            ma = sum(recent_rewards)/args.ma_window
            if ma > best_ma_reward:
                best_ma_reward = ma
                save_checkpoint(agent, os.path.join(args.checkpoint_dir, "dqn_flappy_best.pt"))

        # Llamar al coach cada N episodios
        if args.coach_every and ep % args.coach_every == 0 and len(recent_rewards) > 10:
            metrics = {
                "avg_reward": sum(recent_rewards)/len(recent_rewards),
                "avg_loss": sum(recent_losses)/len(recent_losses) if recent_losses else None,
                "epsilon": agent.eps,
                "episodes_done": ep
            }
            proposal = suggest_hyperparams(llm, metrics)
            if proposal:
                print(f"\n[COACH] Propuesta en episodio {ep}: {proposal}")
                # Aplicar cambios solo a claves numéricas conocidas
                for key in ["lr", "gamma", "eps_decay_steps", "batch", "target_sync"]:
                    if key in proposal and proposal[key] is not None:
                        cfg[key] = proposal[key]
                save_config(cfg, args.config)
                print(f"[COACH] Configuración actualizada y guardada en {args.config}")

    log_f.close()
    save_checkpoint(agent, os.path.join(args.checkpoint_dir, "dqn_flappy_latest.pt"))
    print("[FIN] Entrenamiento completado.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar DQN con ajuste automático vía LLM Coach")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--runs-dir", type=str, default="runs")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--ma-window", type=int, default=50)
    parser.add_argument("--coach-every", type=int, default=100, help="Cada cuántos episodios llamar al LLM Coach")
    args = parser.parse_args()
    train(args)

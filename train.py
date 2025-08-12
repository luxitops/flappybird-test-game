import os
import sys
import csv
import time
import yaml
import math
import argparse
import signal
from collections import deque

import torch
from env_wrapper import FlappyEnv
from rl_agent import DQNAgent

DEFAULT_CFG = {
    "lr": 1e-3,
    "gamma": 0.99,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay": 0.9995,
    "batch": 64,
    "target_sync": 1000,
    "replay": 50000,
    "llm_model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # no se usa aquí, pero lo dejamos por compatibilidad
}

def load_config(path: str | None) -> dict:
    cfg = {}
    if path and os.path.exists(path):
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
    for k, v in DEFAULT_CFG.items():
        cfg.setdefault(k, v)
    return cfg

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def save_checkpoint(agent: DQNAgent, path: str):
    ensure_dir(os.path.dirname(path) or ".")
    torch.save(agent.q.state_dict(), path)

def train(args):

    cfg = load_config(args.config)

    env = FlappyEnv(display_screen=False, action_repeat=2, frame_stack=4)

    agent = DQNAgent(env.state_dim, env.n_actions, cfg)

    if args.resume and os.path.exists(args.resume):
        sd = torch.load(args.resume, map_location=agent.device)
        agent.q.load_state_dict(sd)
        agent.qt.load_state_dict(sd)
        print(f"[OK] Reanudando desde: {args.resume}")

    # Logging
    ensure_dir(args.checkpoint_dir)
    ensure_dir(args.runs_dir)
    log_path = os.path.join(args.runs_dir, "train_log.csv")
    new_log_file = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline="", encoding="utf-8")
    log_w = csv.writer(log_f)
    if new_log_file:
        log_w.writerow(["episode", "reward", "score_real", "steps", "epsilon", "loss_avg", "timestamp"])

    interrupted = {"flag": False}
    def handle_sigint(signum, frame):
        print("\n[!] Interrumpido por usuario. Guardando checkpoint antes de salir...")
        interrupted["flag"] = True
    signal.signal(signal.SIGINT, handle_sigint)

    best_ma_reward = -1e9
    ma_window = args.ma_window
    recent_rewards = deque(maxlen=ma_window)

    global_step = 0
    start_time = time.time()

    try:
        for ep in range(1, args.episodes + 1):
            s = env.reset()
            done = False
            total_reward = 0.0
            ep_losses = []
            steps = 0
            start_score = env.game.getScore() if hasattr(env, "game") else 0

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
                global_step += 1

            score_real = (env.game.getScore() if hasattr(env, "game") else start_score) - start_score
            loss_avg = sum(ep_losses)/len(ep_losses) if ep_losses else math.nan
            recent_rewards.append(total_reward)

            # Log
            log_w.writerow([ep, f"{total_reward:.6f}", int(score_real), steps, f"{agent.eps:.6f}", f"{loss_avg:.6f}", int(time.time())])
            if ep % 10 == 0:  
                log_f.flush()

            # Checkpoints
            if args.save_every and ep % args.save_every == 0:
                path = os.path.join(args.checkpoint_dir, f"dqn_flappy_ep{ep}.pt")
                save_checkpoint(agent, path)
                save_checkpoint(agent, os.path.join(args.checkpoint_dir, "dqn_flappy_latest.pt"))
                print(f"[CKPT] Guardado: {path}")

            if len(recent_rewards) == ma_window:
                ma = sum(recent_rewards)/ma_window
                if ma > best_ma_reward:
                    best_ma_reward = ma
                    path = os.path.join(args.checkpoint_dir, "dqn_flappy_best.pt")
                    save_checkpoint(agent, path)
                    print(f"[BEST] Nueva media móvil {ma:.2f}. Guardado mejor modelo en: {path}")

            # Progreso
            if ep % max(1, args.log_every) == 0:
                elapsed = time.time() - start_time
                print(f"[EP {ep:05d}] reward={total_reward:.2f} score={score_real} steps={steps} eps={agent.eps:.3f} "
                      f"loss={loss_avg:.4f} | t={elapsed/60:.1f}m")

            if interrupted["flag"]:
                break

    finally:
        save_checkpoint(agent, os.path.join(args.checkpoint_dir, "dqn_flappy_latest.pt"))
        log_f.close()
        print("[FIN] Entrenamiento finalizado. Checkpoint 'latest' guardado.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar DQN para Flappy Bird (sin Streamlit).")
    parser.add_argument("--episodes", type=int, default=500, help="N episodios a entrenar.")
    parser.add_argument("--max-steps", type=int, default=5000, help="Máximo de pasos por episodio.")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Carpeta de checkpoints.")
    parser.add_argument("--runs-dir", type=str, default="runs", help="Carpeta de logs (CSV).")
    parser.add_argument("--config", type=str, default="config.yaml", help="Ruta a config.yaml.")
    parser.add_argument("--resume", type=str, default=None, help="Ruta a checkpoint para reanudar (.pt).")
    parser.add_argument("--save-every", type=int, default=50, help="Guardar ckpt cada N episodios (0=desactiva).")
    parser.add_argument("--log-every", type=int, default=10, help="Imprimir progreso cada N episodios.")
    parser.add_argument("--ma-window", type=int, default=50, help="Ventana para media móvil (best model).")
    args = parser.parse_args()

    train(args)

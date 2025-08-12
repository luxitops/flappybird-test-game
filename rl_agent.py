import random, collections, numpy as np, torch
import torch.nn as nn
import torch.optim as optim

class QNet(nn.Module):
    def __init__(self, state_dim, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, n_actions)
        )
    def forward(self, x): return self.net(x)

class Replay:
    def __init__(self, cap=100_000):
        self.buf = collections.deque(maxlen=cap)
    def push(self, *tr): self.buf.append(tuple(tr))
    def sample(self, bs): return random.sample(self.buf, bs)
    def __len__(self): return len(self.buf)

class DQNAgent:
    def __init__(self, state_dim, n_actions, cfg):
        self.q = QNet(state_dim, n_actions)
        self.qt = QNet(state_dim, n_actions)
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = optim.Adam(self.q.parameters(), lr=cfg["lr"])
        self.gamma = cfg["gamma"]
        self.n_actions = n_actions

        self.eps_start = cfg.get("eps_start", 1.0)
        self.eps_end = cfg.get("eps_end", 0.05)
        self.eps_decay_steps = cfg.get("eps_decay_steps", 200_000)  
        self.step_count = 0

        self.batch = cfg["batch"]
        self.sync = cfg["target_sync"]
        self.replay = Replay(cfg.get("replay", 100_000))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q.to(self.device); self.qt.to(self.device)

        self.learn_starts = cfg.get("learn_starts", 10_000)    
        self.train_freq   = cfg.get("train_freq", 4)           
        self.max_grad_norm = cfg.get("max_grad_norm", 10.0)    
        self.loss_fn = nn.SmoothL1Loss()

    @property
    def eps(self):
        t = min(self.step_count, self.eps_decay_steps)
        frac = 1.0 - (t / self.eps_decay_steps)
        return self.eps_end + (self.eps_start - self.eps_end) * max(frac, 0.0)

    def act(self, state):
        self.step_count += 1
        if random.random() < self.eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.q(s)
            return int(torch.argmax(q, dim=1).item())

    def remember(self, *tr): self.replay.push(*tr)

    def learn(self):
        # warmup
        if len(self.replay) < self.learn_starts or (self.step_count % self.train_freq != 0):
            return 0.0
        batch = self.replay.sample(self.batch)
        s, a, r, sn, d = zip(*batch)
        s  = torch.tensor(np.array(s),  dtype=torch.float32, device=self.device)
        a  = torch.tensor(a, dtype=torch.long, device=self.device).unsqueeze(1)
        r  = torch.tensor(r, dtype=torch.float32, device=self.device).unsqueeze(1)
        sn = torch.tensor(np.array(sn), dtype=torch.float32, device=self.device)
        d  = torch.tensor(d, dtype=torch.float32, device=self.device).unsqueeze(1)

        qsa = self.q(s).gather(1, a)

        with torch.no_grad():
            a_star = torch.argmax(self.q(sn), dim=1, keepdim=True)
            q_next = self.qt(sn).gather(1, a_star)
            target = r + (1 - d) * self.gamma * q_next

        loss = self.loss_fn(qsa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.max_grad_norm)
        self.opt.step()

        if self.step_count % self.sync == 0:
            self.qt.load_state_dict(self.q.state_dict())

        return float(loss.item())

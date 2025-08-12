import numpy as np
from collections import deque
from ple import PLE
from ple.games.flappybird import FlappyBird

class FlappyEnv:
    def __init__(self, fps=30, display_screen=False, seed=0, action_repeat=2, frame_stack=4):
        fps = int(fps)
        self.game = FlappyBird()
        self.env = PLE(self.game, fps=fps, display_screen=display_screen)
        self.env.init()
        self.actions = self.env.getActionSet()  # [no-op, flap]
        self.state_keys = list(self.game.getGameState().keys())
        self.rng = np.random.default_rng(seed)
        self.action_repeat = action_repeat
        self.frame_stack = frame_stack
        self._stack = deque(maxlen=frame_stack)

    def reset(self):
        self.env.reset_game()
        s = self._state()
        self._stack.clear()
        for _ in range(self.frame_stack):
            self._stack.append(s)
        return self._get_obs()

    def step(self, action_idx:int):
        total_r = 0.0
        done = False
        for _ in range(self.action_repeat):
            r = float(self.env.act(self.actions[action_idx]))
            
            if r == 0.0:
                r = 0.01
            total_r += r
            done = self.env.game_over()
            s = self._state()
            self._stack.append(s)
            if done:
                break
        return self._get_obs(), total_r, done, {}

    def _state(self):
        # vector tabular estable
        sdict = self.game.getGameState()
        return np.array([sdict[k] for k in self.state_keys], dtype=np.float32)

    def _get_obs(self):
        # concatena últimos 'frame_stack' estados
        return np.concatenate(list(self._stack), axis=0)

    @property
    def state_dim(self): return len(self.state_keys) * self.frame_stack
    @property
    def n_actions(self): return len(self.actions)

    def get_frame_rgb(self): return self.env.getScreenRGB()
    def score(self): return self.game.getScore()

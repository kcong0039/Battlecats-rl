"""Gymnasium environment wrapping a live Battle Cats battle.

Actions: 0 = wait, 1-5 = deploy slot 0-4, 6 = wallet, 7 = cannon.
Observation: small greyscale frame + hand-made features.
Reward: small bonus for successful deploys, +10 win / -10 loss (win/loss
detection still TODO: needs result-screen templates from your screenshots).

The game runs in real time, so each step() takes ~0.5s. Start a stage before
reset() returns; automating stage start (tapping through menus) comes later.
"""
import time

import gymnasium as gym
import numpy as np

from . import layout, vision
from .device import Device

ACTIONS = ["wait"] + [f"slot{i}" for i in range(5)] + ["wallet", "cannon"]


class BattleCatsEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, step_seconds: float = 0.5, max_steps: int = 600):
        self.dev = Device()
        self.step_seconds = step_seconds
        self.max_steps = max_steps
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Dict({
            "frame": gym.spaces.Box(0, 255, (72, 128), np.uint8),
            "features": gym.spaces.Box(0, 1, (12,), np.float32),
        })

    def _obs(self, img):
        return {"frame": vision.observation(img), "features": vision.features(img)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        input("Start a stage in the emulator, then press Enter...")
        self.steps = 0
        img = self.dev.screenshot()
        return self._obs(img), {}

    def step(self, action):
        before = self.dev.screenshot()
        name = ACTIONS[action]
        reward = 0.0
        if name.startswith("slot"):
            i = int(name[4:])
            if vision.slots_ready(before)[i]:
                self.dev.tap_box(layout.SLOTS[i])
                reward += 0.01
        elif name == "wallet" and vision.wallet_ready(before):
            self.dev.tap_box(layout.WALLET)
        elif name == "cannon" and vision.cannon_ready(before):
            self.dev.tap_box(layout.CANNON)
        time.sleep(self.step_seconds)

        img = self.dev.screenshot()
        self.steps += 1
        terminated = not vision.in_battle(img)
        # TODO: tell win from loss with templates of the result screens.
        truncated = self.steps >= self.max_steps
        return self._obs(img), reward, terminated, truncated, {"action": name}

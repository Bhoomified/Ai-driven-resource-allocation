"""Approach C (Bhoomi): tabular Q-learning for the scaling decision.

State  (all in pods, so it does not depend on the trace's traffic level)
    gap_fc   pods needed for the tau* forecast over minutes d..H minus pods billed   (clipped -3..6)
    gap_now  pods needed for the current load minus pods ready                     (clipped -3..6)
    pend     pods still starting: 0, 1, 2+
    size     pods billed, bucketed: 1, 2-3, 4-6, 7-10, 11+
Actions  change in pods: -1, 0, +1, +2, +4
Reward   -(pods billed + c_u * slow requests + c_change * |pod change|) / reward_scale   (maths 5.8)
Update   Q(s,a) <- Q(s,a) + alpha [ r + gamma max_a' Q(s',a') - Q(s,a) ]
Prior    Q starts at -1/(1-gamma) with a +1 bonus on the newsvendor action, so the agent starts
         from the rule and only deviates where experience says it pays
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from kubecast.interfaces import quantile_at

ACTIONS = np.array([-1, 0, 1, 2, 4])
GAP = np.arange(-3, 7)                      # 10 values
SIZE_EDGES = [1, 3, 6, 10]                  # buckets: <=1, 2-3, 4-6, 7-10, 11+


class QAgent:
    def __init__(self, cost_ratio=9.0, alpha=0.1, gamma=0.95, seed=0, reward_scale=8.0, change_cost=0.5):
        self.tau = cost_ratio / (1 + cost_ratio)
        self.name = f"qlearning_tau{self.tau:.2f}"
        self.alpha, self.gamma, self.reward_scale, self.change_cost = alpha, gamma, reward_scale, change_cost
        # Start every state at roughly the discounted cost of a typical minute (-1 / (1 - gamma)),
        # with a small bonus on the newsvendor action, so untried actions never look attractive.
        self.Q = np.full((len(GAP), len(GAP), 3, len(SIZE_EDGES) + 1, len(ACTIONS)), -1.0 / (1 - gamma))
        for s in np.ndindex(self.Q.shape[:-1]):
            self.Q[s + (self.prior_action(s),)] += 1.0
        self.rng = np.random.default_rng(seed)
        self.eps = 0.0                      # exploration; set during training only
        self.train_seconds = 0.0

    # ---------------------------------------------------------------- state
    def state(self, obs):
        mu, billed = obs["mu"], obs["billed"]
        need_now = math.ceil(obs["y"] / mu)
        need_fc = need_now
        if obs["forecast"] is not None:
            need_fc = max(need_now, math.ceil(float(np.max(quantile_at(obs["forecast"], self.tau)[obs["d"] - 1 :])) / mu))
        g_fc = int(np.clip(need_fc - billed, -3, 6)) + 3
        g_now = int(np.clip(need_now - obs["ready"], -3, 6)) + 3
        pend = min(obs["pending"], 2)
        size = int(np.searchsorted(SIZE_EDGES, billed, side="left"))
        return (g_fc, g_now, pend, size)

    @staticmethod
    def prior_action(s):
        """What the newsvendor rule would do. Used for states the agent has never visited."""
        g = max(s[0] - 3, s[1] - 3)
        if g > 0:
            for i, a in enumerate(ACTIONS):
                if a >= g:
                    return i
            return len(ACTIONS) - 1
        return 0 if g < 0 else 1          # index 0 = -1 pod, index 1 = hold

    def act(self, s):
        if self.rng.random() < self.eps:
            return int(self.rng.integers(len(ACTIONS)))
        return int(np.argmax(self.Q[s]))

    def decide(self, obs):
        self._s = self.state(obs)
        self._a = self.act(self._s)
        return obs["billed"] + int(ACTIONS[self._a])

    # ---------------------------------------------------------------- training
    def train(self, make_env, windows, episodes=300, eps_start=1.0, eps_end=0.05, verbose=True):
        """make_env(seed) -> ClusterEnv. windows: list of (start, stop) in the training period."""
        t0 = time.time()
        history = []
        for ep in range(episodes):
            self.eps = eps_start + (eps_end - eps_start) * ep / max(episodes - 1, 1)
            start, stop = windows[self.rng.integers(len(windows))]
            env = make_env(int(self.rng.integers(1 << 30)))
            obs = env.reset(start)
            total = 0.0
            for _ in range(start, stop - 1):
                s = self.state(obs)
                a = self.act(s)
                obs, cost, _ = env.step(obs["billed"] + int(ACTIONS[a]))
                r = -(cost + self.change_cost * abs(int(ACTIONS[a]))) / self.reward_scale   # maths 5.8
                s2 = self.state(obs)
                self.Q[s + (a,)] += self.alpha * (r + self.gamma * self.Q[s2].max() - self.Q[s + (a,)])
                total += cost
            history.append({"episode": ep, "eps": self.eps, "cost": total})
            if verbose and (ep + 1) % 25 == 0:
                print(f"episode {ep + 1}/{episodes}  eps {self.eps:.2f}  cost {total:,.0f}")
        self.eps = 0.0
        self.train_seconds = time.time() - t0
        return history

    def visited_share(self):
        init = np.full(self.Q.shape, -1.0 / (1 - self.gamma))
        return float((np.abs(self.Q - init).sum(-1) > 1.0 + 1e-9).mean())

    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / f"q_table_tau{self.tau:.2f}.npy", self.Q)
        (out / "state_bins.json").write_text(json.dumps({"actions": ACTIONS.tolist(), "gap": GAP.tolist(),
                                                         "size_edges": SIZE_EDGES, "alpha": self.alpha,
                                                         "gamma": self.gamma}, indent=2))

    @classmethod
    def load(cls, in_dir, cost_ratio):
        a = cls(cost_ratio)
        a.Q = np.load(Path(in_dir) / f"q_table_tau{a.tau:.2f}.npy")
        return a

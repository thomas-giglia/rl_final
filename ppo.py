"""
PPO in plain numpy (proposal Section 4.2)
=========================================
Actor-critic with separate networks, both 2 hidden layers of 64 tanh units.
The policy is Gaussian, with a learned standard deviation per action dimension
(not state dependent, which is the usual choice for PPO). Advantages use GAE.
No deep learning library is needed, so this runs anywhere numpy does.
"""
import numpy as np


class MLP:
    def __init__(self, sizes, rng, out_scale=1.0):
        self.W, self.b = [], []
        for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            q, _ = np.linalg.qr(rng.normal(size=(max(a, b), min(a, b))))
            w = (q if a >= b else q.T)[:a, :b]                  # orthogonal init
            gain = out_scale if k == len(sizes) - 2 else np.sqrt(2)
            self.W.append(w * gain)
            self.b.append(np.zeros(b))

    @property
    def params(self):
        return self.W + self.b

    def forward(self, x, keep=False):
        hs = [x]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if k < len(self.W) - 1:
                x = np.tanh(x)
            hs.append(x)
        if keep:
            self._hs = hs
        return x

    def backward(self, dout):
        """Gradients of the last forward(keep=True) call, as a list matching params."""
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        d = dout
        for k in range(len(self.W) - 1, -1, -1):
            h_in = self._hs[k]
            gW[k], gb[k] = h_in.T @ d, d.sum(0)
            if k:
                d = (d @ self.W[k].T) * (1 - self._hs[k] ** 2)
        return gW + gb


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, max_norm=0.5):
        norm = np.sqrt(sum((g * g).sum() for g in grads))
        scale = min(1.0, max_norm / (norm + 1e-8))
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            g = g * scale
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


class RunningNorm:
    def __init__(self, dim):
        self.mean, self.var, self.count = np.zeros(dim), np.ones(dim), 1e-4

    def update(self, x):
        bm, bv, n = x.mean(0), x.var(0), len(x)
        delta, tot = bm - self.mean, self.count + n
        self.mean = self.mean + delta * n / tot
        self.var = (self.var * self.count + bv * n + delta ** 2 * self.count * n / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -5, 5)


class PPO:
    def __init__(self, obs_dim, act_dim, seed, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2,
                 epochs=10, minibatch=1024, ent_coef=0.0, target_kl=0.02, hidden=64):
        self.rng = np.random.default_rng(seed)
        self.actor = MLP([obs_dim, hidden, hidden, act_dim], self.rng, 0.01)
        self.critic = MLP([obs_dim, hidden, hidden, 1], self.rng, 1.0)
        self.log_std = np.full(act_dim, -0.5)
        self.opt_a = Adam(self.actor.params + [self.log_std], lr)
        self.opt_c = Adam(self.critic.params, lr)
        self.norm = RunningNorm(obs_dim)
        self.gamma, self.lam, self.clip, self.epochs = gamma, lam, clip, epochs
        self.minibatch, self.ent_coef, self.target_kl = minibatch, ent_coef, target_kl

    # -- acting --
    def act(self, obs_n):
        mu = self.actor.forward(obs_n)
        std = np.exp(self.log_std)
        a = mu + std * self.rng.normal(size=mu.shape)
        return a, self._logp(a, mu)

    def _logp(self, a, mu):
        z = (a - mu) / np.exp(self.log_std)
        return -0.5 * (z * z).sum(1) - self.log_std.sum() - 0.5 * len(self.log_std) * np.log(2 * np.pi)

    def value(self, obs_n):
        return self.critic.forward(obs_n)[:, 0]

    def deterministic(self, obs):
        return self.actor.forward(self.norm(obs))

    # -- learning --
    def gae(self, rew, val, done, last_val):
        T = len(rew)
        adv = np.zeros_like(rew)
        g = 0
        for t in range(T - 1, -1, -1):
            nxt = last_val if t == T - 1 else val[t + 1]
            nonterm = 1.0 - done[t]
            delta = rew[t] + self.gamma * nxt * nonterm - val[t]
            g = delta + self.gamma * self.lam * nonterm * g
            adv[t] = g
        return adv, adv + val

    def update(self, obs, act, logp_old, adv, ret):
        n = len(obs)
        stats = dict(kl=0.0, clipfrac=0.0, epochs=0)
        for ep in range(self.epochs):
            perm = self.rng.permutation(n)
            kls = []
            for k in range(0, n, self.minibatch):
                b = perm[k:k + self.minibatch]
                B = len(b)
                A = adv[b]
                A = (A - A.mean()) / (A.std() + 1e-8)
                mu = self.actor.forward(obs[b], keep=True)
                std = np.exp(self.log_std)
                lp = self._logp(act[b], mu)
                ratio = np.exp(lp - logp_old[b])
                s1, s2 = ratio * A, np.clip(ratio, 1 - self.clip, 1 + self.clip) * A
                g = np.where(s1 <= s2, -A * ratio, 0.0) / B          # d loss / d logp
                z = (act[b] - mu) / std
                d_mu = g[:, None] * z / std
                d_logstd = (g[:, None] * (z * z - 1)).sum(0) - self.ent_coef
                self.opt_a.step(self.actor.backward(d_mu) + [d_logstd])
                v = self.critic.forward(obs[b], keep=True)[:, 0]
                self.opt_c.step(self.critic.backward(((v - ret[b]) / B)[:, None]))
                kls.append(np.mean(logp_old[b] - lp))
                stats["clipfrac"] = np.mean(np.abs(ratio - 1) > self.clip)
            stats["kl"], stats["epochs"] = float(np.mean(kls)), ep + 1
            if stats["kl"] > 1.5 * self.target_kl:
                break
        self.log_std = np.clip(self.log_std, -3.0, 0.5)
        self.opt_a.p[-1] = self.log_std
        return stats

    # -- saving --
    def state(self):
        d = {f"a{k}": p for k, p in enumerate(self.actor.params)}
        d.update({f"c{k}": p for k, p in enumerate(self.critic.params)})
        d.update(log_std=self.log_std, norm_mean=self.norm.mean, norm_var=self.norm.var)
        return d

"""Page-Hinkley test for a lasting increase in a stream (here: forecast scores).

    m_T = sum_{t<=T} (x_t - mean_t - delta),   M_T = min_{t<=T} m_t,   alarm if m_T - M_T > lam
"""


class PageHinkley:
    def __init__(self, delta: float = 0.005, lam: float = 5.0):
        self.delta, self.lam = delta, lam
        self.reset()

    def reset(self):
        self.n, self.mean, self.m, self.M = 0, 0.0, 0.0, 0.0

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.m += x - self.mean - self.delta
        self.M = min(self.M, self.m)
        return (self.m - self.M) > self.lam

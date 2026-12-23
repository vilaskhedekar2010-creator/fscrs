"""Binary feature-block selection with Fossa, GA and PSO under an equal
budget of fitness-function evaluations (NFE).

Fossa Optimization Algorithm (FOA) follows Hamadneh et al., Int. J. Intell.
Eng. Syst. 17(5), 2024:
  Phase 1 (exploration, attacking a lemur):
      SL  ~ uniform from candidate lemurs CL_i = {X_k : F_k < F_i} U {X_best}
      x_new = x + r * (SL - I * x),   r ~ U(0,1)^D,  I ~ {1, 2}
  Phase 2 (exploitation, chasing):
      x_new = x + (1 - 2r) * (ub - lb) / t
Both phases use greedy replacement. Continuous positions in [0,1] are mapped to
a binary block mask with threshold 0.5.
"""
import numpy as np

from fscrs import config
from fscrs.metrics import ndcg_batch


class BlockFitness:
    """fitness(mask) = (1 - mean nDCG@k on validation queries) + lambda * |mask|/D.
    Lower is better. Cosine similarity of selected blocks is computed from
    pre-computed per-block similarity matrices, so one evaluation is cheap."""

    def __init__(self, blocks, nonempty, q_idx, grades):
        self.D = len(blocks)
        self.q_idx = np.asarray(q_idx)
        self.grades = grades
        self.S = np.stack([(b[self.q_idx] @ b.T).toarray().astype(np.float32) for b in blocks])
        self.e_q = nonempty[self.q_idx]                     # (Q, D)
        self.e_d = nonempty                                 # (N, D)
        self.cache = {}
        self.nfe = 0
        self.history = []                                   # best-so-far after each NFE
        self.best = np.inf

    def scores(self, mask):
        m = np.asarray(mask, dtype=np.float32)
        num = np.tensordot(m, self.S, axes=1)
        nq = np.sqrt(self.e_q @ m)[:, None]
        nd = np.sqrt(self.e_d @ m)[None, :]
        s = np.divide(num, nq * nd, out=np.zeros_like(num), where=(nq * nd) > 0)
        s[np.arange(len(self.q_idx)), self.q_idx] = -np.inf
        return s

    def __call__(self, mask):
        mask = np.asarray(mask, dtype=int)
        self.nfe += 1
        key = mask.tobytes()
        if key not in self.cache:
            if mask.sum() == 0:
                val = 2.0
            else:
                val = (1 - ndcg_batch(self.scores(mask), self.grades)
                       + config.PARSIMONY * mask.sum() / self.D)
            self.cache[key] = val
        val = self.cache[key]
        self.best = min(self.best, val)
        self.history.append(self.best)
        return val

    def reset_counters(self):
        self.nfe, self.history, self.best = 0, [], np.inf


def _budget():
    return config.POP_SIZE * (1 + 2 * config.MAX_ITER)


def _binary(x):
    return (x > 0.5).astype(int)


def fossa(fit, rng):
    N, D, T = config.POP_SIZE, fit.D, config.MAX_ITER
    X = rng.random((N, D))
    F = np.array([fit(_binary(x)) for x in X])
    for t in range(1, T + 1):
        for i in range(N):
            # Phase 1: attack (exploration)
            best = np.argmin(F)
            cand = np.where(F < F[i])[0]
            cand = np.union1d(cand, [best])
            SL = X[rng.choice(cand)]
            I = rng.integers(1, 3)
            x_new = np.clip(X[i] + rng.random(D) * (SL - I * X[i]), 0, 1)
            f_new = fit(_binary(x_new))
            if f_new <= F[i]:
                X[i], F[i] = x_new, f_new
            # Phase 2: chase (exploitation)
            x_new = np.clip(X[i] + (1 - 2 * rng.random(D)) * (1 - 0) / t, 0, 1)
            f_new = fit(_binary(x_new))
            if f_new <= F[i]:
                X[i], F[i] = x_new, f_new
    b = np.argmin(F)
    return _binary(X[b]), F[b]


def genetic(fit, rng, pc=0.9, k_tour=3):
    N, D = config.POP_SIZE, fit.D
    pm = 1.0 / D
    P = rng.integers(0, 2, (N, D))
    F = np.array([fit(p) for p in P])
    while fit.nfe < _budget():
        b = np.argmin(F)
        newP, newF = [P[b].copy()], [F[b]]          # elitism
        while len(newP) < N and fit.nfe < _budget():
            def tour():
                idx = rng.choice(N, k_tour, replace=False)
                return P[idx[np.argmin(F[idx])]]
            a, c = tour(), tour()
            if rng.random() < pc:                    # uniform crossover
                a = np.where(rng.random(D) < 0.5, a, c)
            a = np.where(rng.random(D) < pm, 1 - a, a)   # bit-flip mutation
            newP.append(a); newF.append(fit(a))
        P, F = np.array(newP), np.array(newF)
        if len(P) < N:
            break
    b = np.argmin(F)
    return P[b].astype(int), F[b]


def pso(fit, rng, w=0.7298, c1=1.49618, c2=1.49618, vmax=4.0):
    """Binary PSO (Kennedy & Eberhart, 1997) with sigmoid transfer function."""
    N, D = config.POP_SIZE, fit.D
    Xb = rng.integers(0, 2, (N, D))
    V = rng.uniform(-1, 1, (N, D))
    F = np.array([fit(x) for x in Xb])
    pbest, pF = Xb.copy(), F.copy()
    g = pbest[np.argmin(pF)].copy(); gF = pF.min()
    while fit.nfe < _budget():
        for i in range(N):
            if fit.nfe >= _budget():
                break
            V[i] = np.clip(w * V[i] + c1 * rng.random(D) * (pbest[i] - Xb[i])
                           + c2 * rng.random(D) * (g - Xb[i]), -vmax, vmax)
            Xb[i] = (rng.random(D) < 1 / (1 + np.exp(-V[i]))).astype(int)
            f = fit(Xb[i])
            if f < pF[i]:
                pbest[i], pF[i] = Xb[i].copy(), f
                if f < gF:
                    g, gF = Xb[i].copy(), f
    return g.astype(int), gF


OPTIMISERS = {"Fossa": fossa, "GA": genetic, "PSO": pso}

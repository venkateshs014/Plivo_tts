"""Self-contained CMA-ES (pure numpy, CPU, no external deps).

A compact, faithful implementation of the (mu/mu_w, lambda)-CMA-ES
(Hansen). We only need MINIMIZATION of a scalar objective over a modest
number of dimensions (we search in a low-dim PCA subspace), so this
textbook version is more than enough and adds zero dependencies beyond
numpy — which resemblyzer/torch already pull in.

Usage:
    opt = CMAES(x0, sigma0, seed=0)
    while not opt.stop():
        X = opt.ask()                 # list of candidate vectors
        F = [objective(x) for x in X] # LOWER is better
        opt.tell(X, F)
    best_x, best_f = opt.best()
"""
import numpy as np


class CMAES:
    def __init__(self, x0, sigma0, popsize=None, seed=0, maxiter=100,
                 tol_fun=1e-6, bounds=None):
        self.dim = len(x0)
        n = self.dim
        self.xmean = np.asarray(x0, dtype=np.float64).copy()
        self.sigma = float(sigma0)
        self.rng = np.random.default_rng(seed)
        self.maxiter = maxiter
        self.tol_fun = tol_fun
        self.bounds = bounds  # (lo, hi) arrays or None

        # Strategy parameters: selection
        self.lam = popsize or (4 + int(3 * np.log(n)))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / w.sum()
        self.mueff = 1.0 / np.sum(self.weights ** 2)

        # Adaptation
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1,
                       2 * (self.mueff - 2 + 1 / self.mueff) /
                       ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))

        # Dynamic state
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.B = np.eye(n)
        self.D = np.ones(n)
        self.C = np.eye(n)
        self.iter = 0
        self.best_x = self.xmean.copy()
        self.best_f = np.inf
        self._fhist = []
        self._last_X = None

    def ask(self):
        n = self.dim
        # eigen-update lazily each iteration
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        vals, vecs = np.linalg.eigh(self.C)
        vals = np.clip(vals, 1e-20, None)
        self.D = np.sqrt(vals)
        self.B = vecs
        X = []
        self._z = []
        for _ in range(self.lam):
            z = self.rng.standard_normal(n)
            y = self.B @ (self.D * z)
            x = self.xmean + self.sigma * y
            if self.bounds is not None:
                x = np.clip(x, self.bounds[0], self.bounds[1])
            X.append(x)
        self._last_X = X
        return X

    def tell(self, X, F):
        n = self.dim
        F = np.asarray(F, dtype=np.float64)
        idx = np.argsort(F)
        X = np.asarray(X)
        xold = self.xmean.copy()

        # track best
        if F[idx[0]] < self.best_f:
            self.best_f = float(F[idx[0]])
            self.best_x = X[idx[0]].copy()

        # recombination
        xsel = X[idx[:self.mu]]
        self.xmean = self.weights @ xsel

        # evolution paths
        y = (self.xmean - xold) / self.sigma
        Cinv_sqrt_y = self.B @ ((self.B.T @ y) / self.D)
        self.ps = (1 - self.cs) * self.ps + \
            np.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cinv_sqrt_y
        hsig = (np.linalg.norm(self.ps) /
                np.sqrt(1 - (1 - self.cs) ** (2 * (self.iter + 1))) / self.chiN
                ) < (1.4 + 2 / (n + 1))
        self.pc = (1 - self.cc) * self.pc + \
            hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * y

        # covariance update
        artmp = (xsel - xold) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C +
                  self.c1 * (np.outer(self.pc, self.pc) +
                             (1 - hsig) * self.cc * (2 - self.cc) * self.C) +
                  self.cmu * (artmp.T * self.weights) @ artmp)

        # step size
        self.sigma *= np.exp((self.cs / self.damps) *
                             (np.linalg.norm(self.ps) / self.chiN - 1))

        self._fhist.append(float(F[idx[0]]))
        self.iter += 1

    def stop(self):
        if self.iter >= self.maxiter:
            return True
        if len(self._fhist) > 12:
            recent = self._fhist[-12:]
            if max(recent) - min(recent) < self.tol_fun:
                return True
        if self.sigma < 1e-11:
            return True
        return False

    def best(self):
        return self.best_x, self.best_f

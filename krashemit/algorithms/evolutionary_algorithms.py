"""Python port of evolutionary_algorithms.hpp.

Algorithms: GeneticAlgorithm, ArtificialBeeColony, InvasiveWeedOptimization,
SandCatSwarmOptimization, and GreyWolfOptimizer.

The objective must be callable as f(x). For max_calls support it should expose
an integer ``calls`` attribute (and may expose ``reset()``), like CountedFunction.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, fabs, inf, pi, sqrt
from random import Random
from typing import Callable, Optional, Sequence

Vec = list[float]


class RNG:
    """Single random-number source, analogous to the C++ rng namespace."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.engine = Random(seed)

    def uniform(self, a: float = 0.0, b: float = 1.0) -> float:
        return self.engine.uniform(a, b)

    def normal(self, mean: float = 0.0, sigma: float = 1.0) -> float:
        return self.engine.gauss(mean, sigma)

    def randint(self, lo: int, hi_inclusive: int) -> int:
        return self.engine.randint(lo, hi_inclusive)

    def choice_weighted(self, probabilities: Sequence[float]) -> int:
        total = sum(probabilities)
        threshold = self.uniform(0.0, total)
        cumulative = 0.0
        for i, probability in enumerate(probabilities):
            cumulative += probability
            if threshold < cumulative:
                return i
        return len(probabilities) - 1


_default_rng = RNG()


def vec_clip(x: Sequence[float], lo: Sequence[float], hi: Sequence[float]) -> Vec:
    return [min(max(xi, loi), hii) for xi, loi, hii in zip(x, lo, hi)]


def vec_uniform(lo: Sequence[float], hi: Sequence[float], rng: RNG = _default_rng) -> Vec:
    return [rng.uniform(loi, hii) for loi, hii in zip(lo, hi)]


def vec_add(a: Sequence[float], b: Sequence[float]) -> Vec:
    return [ai + bi for ai, bi in zip(a, b)]


def vec_sub(a: Sequence[float], b: Sequence[float]) -> Vec:
    return [ai - bi for ai, bi in zip(a, b)]


def vec_scale(a: Sequence[float], scalar: float) -> Vec:
    return [ai * scalar for ai in a]


def vec_norm_diff(a: Sequence[float], b: Sequence[float]) -> float:
    return sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


@dataclass
class Solution:
    real_x: Vec
    f: float = inf

    def __lt__(self, other: "Solution") -> bool:
        return self.f < other.f


class BaseAlgorithm:
    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        Xmin: Sequence[float],
        Xmax: Sequence[float],
        N: int,
        tmax: int,
        printing: bool = False,
        rng: Optional[RNG] = None,
    ) -> None:
        if len(Xmin) != len(Xmax):
            raise ValueError("Xmin and Xmax must have the same length")
        self.f = f
        self.Xmin = list(Xmin)
        self.Xmax = list(Xmax)
        self.dim = len(self.Xmin)
        self.N = N
        self.tmax = tmax
        self.printing = printing
        self.rng = rng if rng is not None else _default_rng
        self.ti = 0
        self.pop_x: list[Vec] = []
        self.pop_f: Vec = []
        self.result = Solution([], inf)
        self.has_result = False

    def eval(self, x: Sequence[float]) -> float:
        return self.f(x)

    def clip(self, x: Sequence[float]) -> Vec:
        return vec_clip(x, self.Xmin, self.Xmax)

    def init_population(self) -> tuple[list[Vec], Vec]:
        pop_x = [vec_uniform(self.Xmin, self.Xmax, self.rng) for _ in range(self.N)]
        pop_f = [self.eval(x) for x in pop_x]
        return pop_x, pop_f

    def update_result(self, pop_x: Sequence[Sequence[float]], pop_f: Sequence[float]) -> None:
        idx = min(range(len(pop_f)), key=pop_f.__getitem__)
        candidate = Solution(list(pop_x[idx]), pop_f[idx])
        if not self.has_result or candidate.f < self.result.f:
            self.result = candidate
            self.has_result = True

    def first_iteration(self) -> None:
        self.ti = 0
        self.pop_x, self.pop_f = self.init_population()
        self.has_result = False
        self.update_result(self.pop_x, self.pop_f)

    def iteration(self) -> bool:
        raise NotImplementedError

    def start_free(self) -> tuple[Vec, float, bool, int]:
        self.first_iteration()
        while self.ti <= self.tmax:
            if self.iteration():
                break
        return list(self.result.real_x), self.result.f, False, self.ti

    def start(
        self,
        canonical_x: Sequence[float],
        epsilon: float,
        y_epsilon: Optional[float] = None,
        max_calls: Optional[int] = None,
    ) -> tuple[Vec, float, int]:
        # epsilon is deliberately unused: this matches the C++ implementation.
        canonical_y = self.eval(canonical_x)
        self.first_iteration()
        while self.ti <= self.tmax:
            if max_calls is not None and getattr(self.f, "calls", 0) >= max_calls:
                if self.printing:
                    print(self.result.f, "ti=", self.ti, "norm=", vec_norm_diff(canonical_x, self.result.real_x))
                    print("Лимит вызовов функции достигнут")
                return list(self.result.real_x), self.result.f, self.ti
            if self.iteration():
                break
            if y_epsilon is not None and fabs(self.result.f - canonical_y) <= y_epsilon:
                if self.printing:
                    print(self.result.f, "ti=", self.ti, "norm=", vec_norm_diff(canonical_x, self.result.real_x))
                return list(self.result.real_x), self.result.f, self.ti
            if max_calls is not None and getattr(self.f, "calls", 0) >= max_calls:
                if self.printing:
                    print(self.result.f, "ti=", self.ti, "norm=", vec_norm_diff(canonical_x, self.result.real_x))
                    print("Лимит вызовов функции достигнут", getattr(self.f, "calls", 0))
                return list(self.result.real_x), self.result.f, self.ti
            if self.printing and self.ti % 250 == 0:
                print("Current result: f=", self.result.f, "ti=", self.ti)
        if self.printing:
            print(self.result.f, "ti=", self.ti, "norm=", vec_norm_diff(canonical_x, self.result.real_x))
        return list(self.result.real_x), self.result.f, self.ti


class GeneticAlgorithm(BaseAlgorithm):
    def __init__(self, f, Xmin, Xmax, N, tmax, crossover_rate=0.9, mutation_rate=0.1,
                 elite=2, tournament_k=3, sbx_eta=15.0, printing=False, rng=None):
        super().__init__(f, Xmin, Xmax, N, tmax, printing, rng)
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite = elite
        self.tournament_k = tournament_k
        self.sbx_eta = sbx_eta

    def tournament_select(self) -> Vec:
        best = -1
        best_f = inf
        for _ in range(self.tournament_k):
            idx = self.rng.randint(0, self.N - 1)
            if self.pop_f[idx] < best_f:
                best_f, best = self.pop_f[idx], idx
        return list(self.pop_x[best])

    def sbx(self, p1: Sequence[float], p2: Sequence[float]) -> tuple[Vec, Vec]:
        c1, c2 = [], []
        for a, b in zip(p1, p2):
            u = self.rng.uniform()
            beta = (2.0 * u) ** (1.0 / (self.sbx_eta + 1.0)) if u <= 0.5 else (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (self.sbx_eta + 1.0))
            c1.append(0.5 * ((1.0 + beta) * a + (1.0 - beta) * b))
            c2.append(0.5 * ((1.0 - beta) * a + (1.0 + beta) * b))
        return self.clip(c1), self.clip(c2)

    def mutate(self, x: Sequence[float]) -> Vec:
        x = list(x)
        for i in range(self.dim):
            if self.rng.uniform() < self.mutation_rate:
                x[i] += self.rng.normal() * (0.1 * (self.Xmax[i] - self.Xmin[i]))
        return self.clip(x)

    def iteration(self) -> bool:
        self.ti += 1
        order = sorted(range(self.N), key=self.pop_f.__getitem__)
        elite_x = [list(self.pop_x[order[i]]) for i in range(self.elite)]
        elite_f = [self.pop_f[order[i]] for i in range(self.elite)]
        new_x: list[Vec] = []
        while len(new_x) < self.N - self.elite:
            p1, p2 = self.tournament_select(), self.tournament_select()
            c1, c2 = self.sbx(p1, p2) if self.rng.uniform() < self.crossover_rate else (p1, p2)
            new_x.append(self.mutate(c1))
            new_x.append(self.mutate(c2))
        new_x = new_x[:self.N - self.elite]
        new_f = [self.eval(x) for x in new_x]
        self.pop_x, self.pop_f = elite_x + new_x, elite_f + new_f
        self.update_result(self.pop_x, self.pop_f)
        if self.printing:
            print(f"{self.ti}) GA best: {self.result.f}")
        return False


class ArtificialBeeColony(BaseAlgorithm):
    def __init__(self, f, Xmin, Xmax, N, tmax, limit=None, printing=False, rng=None):
        super().__init__(f, Xmin, Xmax, N, tmax, printing, rng)
        self.limit = limit if limit is not None else N * self.dim
        self.trial: Vec = []

    def first_iteration(self) -> None:
        super().first_iteration()
        self.trial = [0.0] * self.N

    @staticmethod
    def fitness_one(fv: float) -> float:
        return 1.0 / (1.0 + fv) if fv >= 0 else 1.0 + fabs(fv)

    def new_candidate(self, i: int) -> Vec:
        k = i
        while k == i:
            k = self.rng.randint(0, self.N - 1)
        candidate = [self.pop_x[i][d] + self.rng.uniform(-1.0, 1.0) * (self.pop_x[i][d] - self.pop_x[k][d]) for d in range(self.dim)]
        return self.clip(candidate)

    def employed_phase(self) -> None:
        for i in range(self.N):
            candidate = self.new_candidate(i)
            cand_f = self.eval(candidate)
            if cand_f < self.pop_f[i]:
                self.pop_x[i], self.pop_f[i], self.trial[i] = candidate, cand_f, 0.0
            else:
                self.trial[i] += 1.0

    def onlooker_phase(self) -> None:
        fit = [self.fitness_one(value) for value in self.pop_f]
        total = sum(fit)
        prob = [value / total for value in fit]
        for _ in range(self.N):
            i = self.rng.choice_weighted(prob)
            candidate = self.new_candidate(i)
            cand_f = self.eval(candidate)
            if cand_f < self.pop_f[i]:
                self.pop_x[i], self.pop_f[i], self.trial[i] = candidate, cand_f, 0.0
            else:
                self.trial[i] += 1.0

    def scout_phase(self) -> None:
        for i in range(self.N):
            if self.trial[i] > self.limit:
                self.pop_x[i] = vec_uniform(self.Xmin, self.Xmax, self.rng)
                self.pop_f[i] = self.eval(self.pop_x[i])
                self.trial[i] = 0.0

    def iteration(self) -> bool:
        self.ti += 1
        self.employed_phase()
        self.onlooker_phase()
        self.scout_phase()
        self.update_result(self.pop_x, self.pop_f)
        if self.printing:
            print(f"{self.ti}) ABC best: {self.result.f}")
        return False


class InvasiveWeedOptimization(BaseAlgorithm):
    def __init__(self, f, Xmin, Xmax, N, tmax, n_min=1, n_max=5, s_max=None,
                 sigma_initial=None, sigma_final=None, m_exp=3.0, printing=False, rng=None):
        super().__init__(f, Xmin, Xmax, N, tmax, printing, rng)
        self.n_min, self.n_max = n_min, n_max
        self.s_max = s_max if s_max is not None else 2 * N
        self.sigma_initial = list(sigma_initial) if sigma_initial is not None else [0.5 * (b - a) for a, b in zip(self.Xmin, self.Xmax)]
        self.sigma_final = list(sigma_final) if sigma_final is not None else [0.001 * (b - a) for a, b in zip(self.Xmin, self.Xmax)]
        self.m_exp = m_exp

    def sigma(self) -> Vec:
        ratio = ((self.tmax - self.ti) / self.tmax) ** self.m_exp
        return [final + (initial - final) * ratio for initial, final in zip(self.sigma_initial, self.sigma_final)]

    def iteration(self) -> bool:
        self.ti += 1
        f_min, f_max = min(self.pop_f), max(self.pop_f)
        sig = self.sigma()
        new_x_list: list[Vec] = []
        new_f_list: Vec = []
        for i, parent in enumerate(self.pop_x):
            n_seeds = self.n_min if f_max == f_min else round(self.n_min + ((f_max - self.pop_f[i]) / (f_max - f_min)) * (self.n_max - self.n_min))
            for _ in range(n_seeds):
                seed = self.clip([parent[d] + sig[d] * self.rng.normal() for d in range(self.dim)])
                new_x_list.append(seed)
                new_f_list.append(self.eval(seed))
        all_x, all_f = self.pop_x + new_x_list, self.pop_f + new_f_list
        order = sorted(range(len(all_x)), key=all_f.__getitem__)
        keep = min(len(order), self.s_max)
        self.pop_x = [all_x[order[i]] for i in range(keep)]
        self.pop_f = [all_f[order[i]] for i in range(keep)]
        self.update_result(self.pop_x, self.pop_f)
        if self.printing:
            print(f"{self.ti}) IWO best: {self.result.f}, размер колонии: {len(self.pop_x)}")
        return False


class SandCatSwarmOptimization(BaseAlgorithm):
    def __init__(self, f, Xmin, Xmax, N, tmax, s_m=2.0, printing=False, rng=None):
        super().__init__(f, Xmin, Xmax, N, tmax, printing, rng)
        self.s_m = s_m

    def iteration(self) -> bool:
        self.ti += 1
        rg = self.s_m - self.ti * (self.s_m / self.tmax)
        best = self.result.real_x
        for i in range(self.N):
            r = rg * self.rng.uniform()
            R = 2.0 * rg * self.rng.uniform() - rg
            theta = self.rng.uniform(0.0, 2.0 * pi)
            if self.rng.uniform() < 0.5:
                candidate = [best[d] - r * self.pop_x[i][d] * cos(theta) for d in range(self.dim)]
            else:
                candidate = [best[d] - R * self.pop_x[i][d] for d in range(self.dim)]
            candidate = self.clip(candidate)
            cand_f = self.eval(candidate)
            if cand_f < self.pop_f[i]:
                self.pop_x[i], self.pop_f[i] = candidate, cand_f
        self.update_result(self.pop_x, self.pop_f)
        if self.printing:
            print(f"{self.ti}) SCSO best: {self.result.f}")
        return False


class GreyWolfOptimizer(BaseAlgorithm):
    def leaders(self) -> tuple[Vec, Vec, Vec]:
        order = sorted(range(self.N), key=self.pop_f.__getitem__)[:3]
        return tuple(list(self.pop_x[i]) for i in order)  # type: ignore[return-value]

    def iteration(self) -> bool:
        self.ti += 1
        a = 2.0 - self.ti * (2.0 / self.tmax)
        alpha, beta, delta = self.leaders()
        new_x: list[Vec] = []
        for i in range(self.N):
            total = [0.0] * self.dim
            for leader in (alpha, beta, delta):
                pos = []
                for d in range(self.dim):
                    r1, r2 = self.rng.uniform(), self.rng.uniform()
                    A, C = 2.0 * a * r1 - a, 2.0 * r2
                    D = fabs(C * leader[d] - self.pop_x[i][d])
                    pos.append(leader[d] - A * D)
                total = [x + y for x, y in zip(total, pos)]
            new_x.append(self.clip([value / 3.0 for value in total]))
        new_f = [self.eval(x) for x in new_x]
        self.pop_x, self.pop_f = new_x, new_f
        self.update_result(self.pop_x, self.pop_f)
        if self.printing:
            print(f"{self.ti}) GWO best: {self.result.f}")
        return False

import math
import random
import numpy as np
import copy
from operator import attrgetter
from math import ceil
import graycode

def rand_str():
    s = 'qwertyuiopasdfghjklzxcvbnm'
    k = np.random.choice(len(s), 8, replace=False)
    res = ''
    for ki in k:
        res += s[ki]
    return res

def check_population(country):
    return bool(country.population.size)

vector_check_population = np.vectorize(check_population, signature='()->()')
vector_min = np.vectorize(min, signature='(),()->()')
vector_max = np.vectorize(max, signature='(),()->()')

class GrayIndividual:

    def __init__(self, gray_code, x_min, x_max, genes, function, f_value=None, cached_real_x=None):

        self.x_min = x_min
        self.x_max = x_max
        self.genes = genes
        self.function = function
        self.steps = (self.x_max - self.x_min) / (2 ** (self.genes) - 1)
        self.gray_code = gray_code
        # self.f = self.function(self.real_x)
        self.ep_n = 0

        self._cached_real_x = None if cached_real_x is None else np.array(cached_real_x, dtype=float)

        if f_value is None:
            self.f = self.function(self.real_x)
        else:
            self.f = f_value

    @property
    def real_x(self):
        if self._cached_real_x is not None:
            return self._cached_real_x
        decimal_x = []
        gray_code = copy.deepcopy(self.gray_code)
        for g in self.genes:
            decimal_x.append(graycode.gray_code_to_tc(int(gray_code[:g], base=2)))
            gray_code = gray_code[g:]
        return self.x_min + self.steps * np.array(decimal_x)

    @property
    def decimal_x(self):
        return (self.real_x - self.x_min) / self.steps

    @classmethod
    def generate_from_decimal(cls, decimal, x_min, x_max, genes, function, f_value=None, cached_real_x=None):
        gray_code = ''
        decimal = np.clip(decimal, np.zeros(decimal.size), 2 ** (genes) - 1)
        for i in range(len(decimal)):
            s = '{:0' + str(genes[i]) + 'b}'
            gray_code += s.format(graycode.tc_to_gray_code(int(decimal[i])))

        return cls(gray_code, x_min, x_max, genes, function, f_value=f_value, cached_real_x=cached_real_x)

    def mutation(self, max_mutation=1):
        n = max(0, max_mutation - self.ep_n)
        if n:
            gray_code = copy.deepcopy(self.gray_code)
            k = np.random.choice(len(gray_code), n, replace=False)
            for ki in k:
                b = bool(int(gray_code[ki]))
                b = not b
                b = str(int(b))
                gray_code = gray_code[:ki] + b + gray_code[ki+1:]
            return GrayIndividual(gray_code, self.x_min, self.x_max, self.genes, self.function)
        else:
            return self

    @classmethod
    def crossover(cls, individual1, individual2):
        k = np.random.randint(1, len(individual1.gray_code) - 1, 2)
        while k[0] == k[1]:
            k = np.random.randint(1, len(individual1.gray_code) - 1, 2)
        k = np.sort(k)
        new_gray1 = individual1.gray_code[:k[0]] + individual2.gray_code[k[0]:k[1]] + individual1.gray_code[k[1]:]
        new_gray2 = individual2.gray_code[:k[0]] + individual1.gray_code[k[0]:k[1]] + individual2.gray_code[k[1]:]
        return [
            cls(new_gray1, individual1.x_min, individual1.x_max, individual1.genes, individual1.function),
            cls(new_gray2, individual1.x_min, individual1.x_max, individual1.genes, individual1.function),
        ]

    def __lt__(self, other):
        return self.f < other.f

    def __le__(self, other):
        return self.f <= other.f

    def __gt__(self, other):
        return self.f > other.f

    def __ge__(self, other):
        return self.f >= other.f

class RealIndividual:

    def __init__(self, x, function, x_min, x_max, f_value=None):
        self.x = x
        self.f = function(self.x) if f_value is None else f_value
        self.x_min = x_min
        self.x_max = x_max
        self.ep_n = 0

    def __lt__(self, other):
        return self.f < other.f

    def __le__(self, other):
        return self.f <= other.f

    def __gt__(self, other):
        return self.f > other.f

    def __ge__(self, other):
        return self.f >= other.f

    def __add__(self, other):
        return self.f + other.f

    def __radd__(self, other):
        return self.f + other

    def __truediv__(self, other):
        return self.f / other

    def update_function(self, function):
        self.f = function(self.x)

    @classmethod
    def crossover(cls, individual1, individual2, p, function, x_min, x_max):
        alpha = p
        c_min = vector_min(individual1.x, individual2.x)
        c_max = vector_max(individual1.x, individual2.x)
        I = c_max - c_min
        new_x = np.random.uniform(c_min - I * alpha, c_max + I * alpha)
        new_x = np.clip(new_x, x_min, x_max)
        return [cls(new_x, function, x_min, x_max)]

    def mutation(self, x_min, x_max, function, pmax):
        self.ep_n += 1
        self.x = self.x + pmax * np.random.uniform(-self.x, self.x) / self.ep_n
        self.x = np.clip(self.x, x_min, x_max)
        self.update_function(function)

    @property
    def real_x(self):
        return self.x

def convert_individual(obj, target_cls, genes=None, function=None):
    if isinstance(obj, target_cls):
        return obj

    if function is None:
        function = obj.function if hasattr(obj, "function") else None

    if target_cls is RealIndividual:
        if isinstance(obj, GrayIndividual):
            new_obj = RealIndividual(obj.real_x, function or obj.function, obj.x_min, obj.x_max, f_value=obj.f)
            new_obj.ep_n = obj.ep_n
            return new_obj

    if target_cls is GrayIndividual:
        if isinstance(obj, RealIndividual):
            genes = np.array(genes)

            steps = (obj.x_max - obj.x_min) / (2 ** genes - 1)
            decimal = np.rint((obj.x - obj.x_min) / steps).astype(int)

            new_obj = GrayIndividual.generate_from_decimal(
                decimal=decimal,
                x_min=obj.x_min,
                x_max=obj.x_max,
                genes=genes,
                function=function,
                f_value=obj.f,
                cached_real_x=obj.x,
            )
            new_obj.ep_n = obj.ep_n
            return new_obj

    raise TypeError("Неподдерживаемое преобразование")


class Country:

    def __init__(self, N, x_min, x_max, function, individual_type, genes=None):
        self.f = function
        self.N = N
        self.x_min = np.array(x_min)
        self.x_max = np.array(x_max)
        self.genes = np.array(genes)
        self.name = rand_str()
        self.individual_type = individual_type

        if individual_type == GrayIndividual:
            local_x_min = np.random.randint(np.zeros(self.genes.size), 2 ** self.genes - 1)
            local_x_max = np.random.randint(local_x_min + 1, 2 ** self.genes)
        else:
            local_x_min = np.random.uniform(x_min, x_max)
            local_x_max = np.random.uniform(local_x_min, x_max)
        self.rand_n_individual = np.vectorize(lambda x: x * self.random_individual(local_x_min, local_x_max), signature='()->(n)')
        if individual_type == GrayIndividual:
            self.generate_population = np.vectorize(lambda decimal: GrayIndividual.generate_from_decimal(
                decimal, self.x_min, self.x_max, self.genes, self.f), signature='(n)->()')
        else:
            self.generate_population = np.vectorize(lambda decimal: RealIndividual(decimal, self.f, self.x_min, self.x_max), signature='(n)->()')

        x = self.rand_n_individual(np.ones(self.N))
        self.population = self.generate_population(x)


        self.sort_population()
        self.action = None
        self.enemy = None
        self.ally = None

    def random_individual(self, x_min, x_max):
        if self.individual_type == GrayIndividual:
            return np.random.randint(x_min, x_max)
        else:
            return np.random.uniform(x_min, x_max)

    @property
    def best_function(self):
        return self.population[0].f

    def roulette_function(self, f_min, f_max):
        return (f_max - self.population[0].f) / (f_max - f_min)

    @property
    def avg_function(self):
        return sum([individual.f for individual in self.population]) / self.population.size

    def sort_population(self):
        self.population.sort()

    @staticmethod
    def sigmoid(x: float) -> float:
        x = 20 * x - 10
        return 1.0 / (1.0 + math.exp(-x))

    def reproduction(self, n_min, n_max, p_min, p_max, f_min, f_max, ti, t_max):
        if self.individual_type == GrayIndividual:
            n = ceil((n_max - n_min) * (f_max - self.avg_function) / (f_max - f_min) + n_min)
            n = np.clip(n, n_min, n_max)
            # p2 = (1 - ti / t_max) * (self.avg_function - f_min) / (f_max - f_min)
            new_individuals = []

            for i in range(n):
                if len(self.population) == 2 and self.population[0] == self.population[1]:
                    new_individuals.extend(GrayIndividual.crossover(self.population[0], self.population[1],
                                                                    self.x_min, self.x_max, self.genes, self.f))
                    continue
                k1 = random.randint(0, len(self.population) - 1)
                individual1 = self.population[k1]
                k2 = k1
                while k2 == k1:
                    k2 = random.randint(0, len(self.population) - 1)
                individual2 = self.population[k2]
                new_individuals += GrayIndividual.crossover(individual1, individual2)
        else:
            n = ceil((n_max - n_min) * (f_max - self.avg_function) / (f_max - f_min) + n_min)
            n = np.clip(n, n_min, n_max)
            p = (p_max - p_min) * (1 - ti / t_max) * (self.avg_function - f_min) / (f_max - f_min) + p_min
            p = np.clip(p, p_min, p_max)
            new_individuals = []
            for i in range(2 * n):
                parents = np.random.choice(self.population, 2, replace=False)
                new_individuals += RealIndividual.crossover(parents[0], parents[1], p, self.f, self.x_min, self.x_max)
        self.population = np.append(self.population, np.array(new_individuals))
        self.sort_population()

    # def reproduction(self, n_min, n_max, p_min, p_max, f_min, f_max, ti, t_max):
    #     fx = (f_max - self.avg_function) / (f_max - f_min)
    #     s = self.sigmoid(fx)
    #     n = ceil(s * (n_max - n_min) + n_min)
    #     n = np.clip(n, n_min, n_max)
    #     if self.individual_type == GrayIndividual:
    #         new_individuals = []
    #
    #         for i in range(n):
    #             if len(self.population) == 2 and self.population[0] == self.population[1]:
    #                 new_individuals.extend(GrayIndividual.crossover(self.population[0], self.population[1],
    #                                                                 self.x_min, self.x_max, self.genes, self.f))
    #                 continue
    #             k1 = random.randint(0, len(self.population) - 1)
    #             individual1 = self.population[k1]
    #             k2 = k1
    #             while k2 == k1:
    #                 k2 = random.randint(0, len(self.population) - 1)
    #             individual2 = self.population[k2]
    #             new_individuals += GrayIndividual.crossover(individual1, individual2)
    #     else:
    #         fx = (self.avg_function - f_min) / (f_max - f_min)
    #         s = self.sigmoid(fx)
    #         p = (p_max - p_min) * (1 - ti / t_max) * s + p_min
    #         p = np.clip(p, p_min, p_max)
    #         new_individuals = []
    #         for i in range(2 * n):
    #             parents = np.random.choice(self.population, 2, replace=False)
    #             new_individuals += RealIndividual.crossover(parents[0], parents[1], p, self.f, self.x_min, self.x_max)
    #     self.population = np.append(self.population, np.array(new_individuals))
    #     self.sort_population()

    # def extinction(self, m_min, m_max, f_min, f_max):
    #     fx = (self.avg_function - f_min) / (f_max - f_min)
    #     s = self.sigmoid(fx)
    #     m = int((m_max - m_min) * s + m_min)
    #     m = np.clip(m, m_min, m_max)
    #     self.population = self.population[:-m]

    def extinction(self, m_min, m_max, f_min, f_max):
        m = int((m_max - m_min) * (self.avg_function - f_min) / (f_max - f_min) + m_min)
        m = np.clip(m, m_min, m_max)
        self.population = self.population[:-m]

    def extinction1(self, n):
        if self.population.size < n:
            return n - self.population.size
        self.population = self.population[:n]
        return 0

    def select_action(self, countries):
        self.action = random.randint(0, 3)
        if self.action == 1:
            ally_list = [country for country in countries if country.action is None and country != self]
            if ally_list:
                self.ally = ally_list.pop(random.randint(0, len(ally_list) - 1))
                self.ally.action = 1
                self.ally.ally = self
            else:
                self.action = random.choice([0, 3])
        if self.action == 2:
            enemy_list = [country for country in countries if country.action is None and country != self]
            if enemy_list:
                self.enemy = enemy_list.pop(random.randint(0, len(enemy_list) - 1))
                self.enemy.action = 2
                self.enemy.enemy = self
            else:
                self.action = random.choice([0, 3])

    def epedemic(self, elite, dead, max_mutation):
        if self.individual_type == GrayIndividual and max_mutation < 1:
            max_mutation = 1
        n_elite = ceil(elite * len(self.population))
        n_dead = ceil(dead * len(self.population))
        self.population = self.population[:-n_dead]
        for i in range(n_elite, self.population.size):
            if self.individual_type == GrayIndividual:
                self.population[i] = self.population[i].mutation(max_mutation)
            else:
                self.population[i].mutation(self.x_min, self.x_max, self.f, max_mutation)
        self.sort_population()
        self.action = None

    # def sabotage(self, n_copy):
    #     for i in range(n_copy):
    #         self.enemy.population.append(copy.copy(self.population[0]))
    #     self.action = None
    #     self.enemy = None

    def motion(self):
        if self.individual_type == GrayIndividual:
            x_best = self.population[0].decimal_x
        else:
            x_best = self.population[0].x
        for i in range(1, len(self.population)):
            if self.individual_type == GrayIndividual:
                self.population[i] = GrayIndividual.generate_from_decimal(
                    self.population[i].decimal_x + np.int64(random.uniform(0, 2) * (x_best - self.population[i].decimal_x)), self.x_min, self.x_max, self.genes, self.f
                )
            else:
                self.population[i].x = self.population[i].x + np.random.uniform(0, 2, self.population[i].x.size) * (
                            x_best - self.population[i].x)
                self.population[i].x = np.clip(self.population[i].x, self.x_min, self.x_max)
                self.population[i].update_function(self.f)
        self.sort_population()
        self.action = None

    def update_individual_type(self):
        for i, individual in enumerate(self.population):
            self.population[i] = convert_individual(individual, self.individual_type, self.genes, self.f)

    @staticmethod
    def trade(country1, country2, k):
        if country1.population.size <= k or country2.population.size <= k:
            k = min(country1.population.size, country2.population.size) // 2

        if k == 0:
            country1.action = None
            country2.action = None
            country1.ally = None
            country2.ally = None
            return

        indexes1 = np.random.choice(country1.population.size, k, replace=False)
        indexes2 = np.random.choice(country2.population.size, k, replace=False)

        traded1 = country1.population[indexes1].copy()
        traded2 = country2.population[indexes2].copy()

        country1.population = np.concatenate([np.delete(country1.population, indexes1), traded2])
        country2.population = np.concatenate([np.delete(country2.population, indexes2), traded1])

        country1.update_individual_type()
        country2.update_individual_type()

        country1.sort_population()
        country2.sort_population()
        country1.action = None
        country2.action = None
        country1.ally = None
        country2.ally = None

    @staticmethod
    def war(country1, country2, l):
        if country1.population.size <= l or country2.population.size <= l:
            l = min(country1.population.size, country2.population.size)

        indexes1 = np.random.choice(country1.population.size, l, replace=False)
        indexes2 = np.random.choice(country2.population.size, l, replace=False)

        war_list1 = country1.population[indexes1]
        war_list2 = country2.population[indexes2]
        country1.population = np.delete(country1.population, indexes1)
        country2.population = np.delete(country2.population, indexes2)
        wins1 = np.where(war_list1 > war_list2)[0].size
        wins2 = np.where(war_list2 > war_list1)[0].size

        if wins1 > wins2:
            country1.population = np.concatenate([country1.population, war_list1, war_list2])
        elif wins2 > wins1:
            country2.population = np.concatenate([country2.population, war_list1, war_list2])
        else:
            country1.population = np.concatenate([country1.population, war_list1])
            country2.population = np.concatenate([country2.population, war_list2])

        country1.update_individual_type()
        country2.update_individual_type()
        country1.sort_population()
        country2.sort_population()
        country1.action = None
        country2.action = None
        country1.enemy = None
        country2.enemy = None


class CountriesAlgorithm:

    def __init__(self, f, x_min, x_max, genes, p, M, N, n, m, k, l, ep, max_mutation, tmax, gray_percent=0.5, printing=False, memory_list=None):
        self.f = f
        self.x_min = x_min
        self.x_max = x_max
        self.n = n
        self.genes = genes
        self.m = m
        self.k = k
        self.M = M
        self.N = N
        self.l = l
        self.ep = ep
        self.p = p
        self.max_mutation = max_mutation
        self.tmax = tmax
        self.countries = []
        self.printing = printing
        self.memory_list = memory_list
        gray_M = int(gray_percent * M)
        real_M = M - gray_M
        for i in range(gray_M):
            self.countries.append(Country(N, self.x_min, self.x_max, self.f, genes=self.genes, individual_type=GrayIndividual))
        for i in range(real_M):
            self.countries.append(Country(N, self.x_min, self.x_max, self.f, individual_type=RealIndividual))

    def start(self):
        self._first_iteration()
        while self.ti <= self.tmax:
            stop = self._iteration()
            if stop:
                break
        return (self.result.real_x, self.result.f, False, self.ti)

    def testing(self, canonical_x, epsilon, y_epsilon=None, max_calls=None):
        canonical_y = self.f(canonical_x)
        self._first_iteration()

        while self.ti <= self.tmax:
            if max_calls:
                if self.f.calls >= max_calls:
                    print(self.result.real_x, self.result.f, self.ti, np.linalg.norm(canonical_x - self.result.real_x))
                    print('Лимит вызовов функции достигнут')
                    return self.result.real_x, self.result.f, self.ti

            stop = self._iteration()
            if stop:
                break

            # if np.linalg.norm(canonical_x - self.result.real_x) < epsilon:
            #     print(self.result.real_x, self.result.f, self.ti, np.linalg.norm(canonical_x - self.result.real_x))
            #     return self.result.real_x, self.result.f, self.ti

            if y_epsilon is not None and abs(self.result.f - canonical_y) <= y_epsilon:
                print(self.result.real_x, self.result.f, self.ti, np.linalg.norm(canonical_x - self.result.real_x))
                return self.result.real_x, self.result.f, self.ti

            if max_calls:
                if self.f.calls >= max_calls:
                    print(self.result.real_x, self.result.f, self.ti, np.linalg.norm(canonical_x - self.result.real_x))
                    print('Лимит вызовов функции достигнут', self.f.calls)
                    return self.result.real_x, self.result.f, self.ti

            if self.ti % 250 == 0:
                print('Current result:', self.result.real_x, self.result.f, self.ti, abs(self.result.f - canonical_y) if canonical_y is not None else None)

        print(self.result.real_x, self.result.f, self.ti, np.linalg.norm(canonical_x - self.result.real_x))
        return self.result.real_x, self.result.f, self.ti

    def _first_iteration(self):
        self.ti = 0
        self.motion = 0
        self.trade = 0
        self.war = 0
        self.epedemic = 0
        if self.memory_list is not None:
            self.memory_list[0] = False

    def _iteration(self):
        self.ti += 1
        for country in self.countries:
            if country.action is None:
                country.select_action(self.countries)
        for country in self.countries:
            if country.action == 0:
                self.motion += 1
                country.motion()
            elif country.action == 1:
                self.trade += 1
                Country.trade(
                    country1=country,
                    country2=country.ally,
                    k=self.k
                )
            elif country.action == 2:
                self.war += 1
                Country.war(
                    country1=country,
                    country2=country.enemy,
                    l=self.l
                )
            elif country.action == 3:
                self.epedemic += 1
                if country.individual_type == GrayIndividual:
                    country.epedemic(
                        elite=self.ep[0],
                        dead=self.ep[1],
                        max_mutation=int((1 - self.ti / self.tmax) * self.max_mutation),
                    )
                else:
                    country.epedemic(
                        elite=self.ep[0],
                        dead=self.ep[1],
                        max_mutation=self.p[1],
                    )
        if not self.countries:
            return True

        indexes = np.where(vector_check_population(self.countries) == True)
        self.countries = [self.countries[i] for i in indexes[0]]

        if not self.countries:
            return True

        self.countries = sorted(self.countries, key=attrgetter('avg_function'))

        f_min = self.countries[0].avg_function
        f_max = self.countries[-1].avg_function
        if f_min == f_max:
            self.countries = sorted(self.countries, key=attrgetter('best_function'))
            self.result = self.countries[0].population[0]
            return True
        e_individuals = []
        for country in self.countries:
            if len(country.population) == 1:
                e_individuals.append(country.population[0])
                continue
            if country.population.size:
                country.reproduction(
                    n_min=self.n[0],
                    n_max=self.n[1],
                    f_min=f_min,
                    f_max=f_max,
                    ti=self.ti,
                    t_max=self.tmax,
                    p_min=self.p[0],
                    p_max=self.p[1],
                )
                country.extinction(
                    m_min=self.m[0],
                    m_max=self.m[1],
                    f_min=f_min,
                    f_max=f_max
                )
        self.countries = [country for country in self.countries if len(country.population)]
        # self.countries = sorted(self.countries, key=attrgetter('best_function'))
        # f_min = self.countries[0].best_function
        # f_max = self.countries[-1].best_function
        # s = sum(country.roulette_function(f_min, f_max) for country in self.countries if len(country.population) > 1)
        # self.countries.reverse()
        # for country in self.countries:
        #     plus = 0
        #     if len(country.population) >= 1:
        #         res = country.extinction1(
        #             max(self.N // 2, ceil(country.roulette_function(f_min, f_max) / s * self.N * self.M)) + plus
        #         )
        #         if res:
        #             plus += res
        #         else:
        #             plus = 0
        #
        # indexes = np.where(vector_check_population(self.countries) == True)
        # self.countries = [self.countries[i] for i in indexes[0]]

        for individual in e_individuals:
            random_country = self.countries[random.randint(0, len(self.countries) - 1)]
            np.append(random_country.population, np.array([
                convert_individual(
                individual, random_country.individual_type, self.genes, self.f)]))
            random_country.sort_population()
        for country in self.countries:
            country.population = country.population[:2 * self.N]
        self.countries = sorted(self.countries, key=attrgetter('best_function'))
        if not self.countries:
            return True
        self.result = self.countries[0].population[0]

        if self.printing:
            print(
                f"{self.ti}) Лучшее решение: {self.result.real_x} - {self.result.f}, Стран осталось: {len(self.countries)}, Движение/Обмен/Войны/Эпидемии: {self.motion}/{self.trade}/{self.war}/{self.epedemic}")
            print(f"Общее количество особей: {sum([len(country.population) for country in self.countries])}")
            # print("++++++++++++++++++++++++++++++++++++++++++++++++++")
            # for i, country in enumerate(self.countries):
            #     print(f'{i + 1})', country.name, len(country.population), country.best_function, country.avg_function, country.individual_type)
            # print("++++++++++++++++++++++++++++++++++++++++++++++++++")

        if self.memory_list is not None:
            self.memory_list[0] = self.ti
            for i in range(len(self.result.real_x)):
                self.memory_list[i + 1] = float(self.result.real_x[i])
            self.memory_list[-1] = float(self.result.f)

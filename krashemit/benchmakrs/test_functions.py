import numpy as np
from functools import wraps


def count_calls(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        try:
            return func(*args, **kwargs)
        except TypeError:
            return func(*args[1:], **kwargs)

    wrapper.calls = 0
    wrapper.reset = lambda: setattr(wrapper, 'calls', 0)
    return wrapper

def convert_numpy(func):
    @wraps(func)
    def wrapper(x, *args, **kwargs):
        if not isinstance(x, np.ndarray):
            return func(np.array(x))
        else:
            return func(x)

    return wrapper


@count_calls
def sphere(x):
    """
    Функция Сферы (De Jong F1)

    f(x) = Σ(xi²), i=1..n

    Область: xi ∈ [-5.12, 5.12]
    Глобальный минимум: f(x*) = 0 в точке x* = (0, ..., 0)
    """
    return np.sum(x ** 2)


@count_calls
def bent_cigar(x):
    """
    Функция Bent Cigar

    f(x) = x1² + 10^6 * Σ(xi²), i=2..n

    Область: xi ∈ [-100, 100]
    Глобальный минимум: f(x*) = 0 в точке x* = (0, ..., 0)
    """
    return x[0] ** 2 + 1e6 * np.sum(x[1:] ** 2)


@count_calls
def discus(x):
    """
    Функция Discus (Tablet)

    f(x) = 10^6 * x1² + Σ(xi²), i=2..n

    Область: xi ∈ [-100, 100]
    Глобальный минимум: f(x*) = 0 в точке x* = (0, ..., 0)
    """
    return 1e6 * x[0] ** 2 + np.sum(x[1:] ** 2)


@count_calls
def zakharov(x):
    """
    Функция Захарова

    f(x) = Σxi² + (Σ0.5i·xi)² + (Σ0.5i·xi)⁴, i=1..n

    Область: xi ∈ [-5, 10]
    Глобальный минимум: f(x*) = 0 в точке x* = (0, ..., 0)
    """
    sum1 = np.sum(x ** 2)
    i = np.arange(1, len(x) + 1)
    sum2 = np.sum(0.5 * i * x)
    return sum1 + sum2 ** 2 + sum2 ** 4


@count_calls
def schwefel_12(x):
    """
    Функция Schwefel 1.2

    f(x) = Σ(Σxj)^2, j=1..i, i=1..n

    Область: xi ∈ [-100, 100]
    Глобальный минимум: f(x*) = 0 в точке x* = (0, ..., 0)
    """
    return np.sum(np.cumsum(x) ** 2)


@count_calls
def schwefel_22(x):
    """
    Функция Schwefel 2.2

    Классическая форма:
    f(x) = Σ|xi| + Π|xi|, i=1..n

    Область: xi ∈ [-100, 100]
    Глобальный минимум: f(x*) = 0 в точке x* = (0, ..., 0)
    """
    abs_x = np.abs(x)
    return np.sum(abs_x) + np.prod(abs_x)


@count_calls
def rastrigin(x):
    """
    Функция Растригина

    f(x) = 10n + Σ[xi² - 10cos(2πxi)], i=1..n

    Область: xi ∈ [-5.12, 5.12]
    Глобальный минимум: f(x*) = 0 в точке x* = (0, ..., 0)
    """
    n = len(x)
    return 10 * n + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


@count_calls
def schwefel(x):
    """
    Функция Швефеля (Schwefel 2.26)

    f(x) = 418.9829n - Σ[xi * sin(sqrt(|xi|))], i=1..n

    Область: xi ∈ [-500, 500]
    Глобальный минимум: f(x*) = 0 в точке x* = (420.9687, ..., 420.9687)
    """
    n = len(x)
    return 418.9829 * n - np.sum(x * np.sin(np.sqrt(np.abs(x))))


@count_calls
def michalewicz(x, m=10):
    """
    Функция Михалевича

    f(x) = -Σ[sin(xi) * sin(i * xi² / π)^(2m)], i=1..n

    Область: xi ∈ [0, π]
    Параметр m обычно равен 10
    """
    i = np.arange(1, len(x) + 1)
    return -np.sum(np.sin(x) * np.sin(i * x ** 2 / np.pi) ** (2 * m))


@count_calls
def st(x):
    """
    Функция Styblinski-Tang

    f(x) = 1/2 * Σ(xi^4 - 16xi^2 + 5xi), i=1..n

    Область: xi ∈ [-100, 100]
    Глобальный минимум: x_i ≈ -2.903534, f(x*) ≈ -39.16599 * n
    """
    return np.sum((x**4 - 16 * x**2 + 5 * x) / 2)


@count_calls
def happy_cat(x):
    """
    Функция Happy Cat

    f(x) = |Σxi² - n|^(1/4) + (0.5 * Σxi² + Σxi) / n + 0.5

    Область: xi ∈ [-5, 5]
    Глобальный минимум: f(x*) = 0 в точке x* = (-1, ..., -1)
    """
    n = len(x)
    sum_sq = np.sum(x ** 2)
    sum_x = np.sum(x)
    return np.abs(sum_sq - n) ** 0.25 + (0.5 * sum_sq + sum_x) / n + 0.5


@count_calls
def griewank(x):
    """
    Функция Гриванка

    f(x) = 1 + (1/4000) * Σxi² - Π[cos(xi / sqrt(i))], i=1..n

    Область: xi ∈ [-600, 600]
    Глобальный минимум: f(x*) = 0 в точке x* = (0, ..., 0)
    """
    sum_sq = np.sum(x ** 2)
    prod_cos = np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1))))
    return sum_sq / 4000 - prod_cos + 1


@count_calls
def ackley(x):
    """
    Функция Акли

    f(x) = -20 * exp(-0.2 * sqrt((1/n) * Σxi²))
           - exp((1/n) * Σcos(2πxi)) + 20 + e

    Область: xi ∈ [-32.768, 32.768]
    Глобальный минимум: f(x*) = 0 в точке x* = (0, ..., 0)
    """
    n = len(x)
    sum1 = np.sum(x ** 2)
    sum2 = np.sum(np.cos(2 * np.pi * x))
    return -20 * np.exp(-0.2 * np.sqrt(sum1 / n)) - np.exp(sum2 / n) + 20 + np.e


@count_calls
def rosenbrock(x):
    """
    Функция Розенброка

    f(x) = Σ[100(xi+1 - xi²)² + (1 - xi)²], i=1..n-1

    Область: xi ∈ [-2.048, 2.048] или в других источниках шире
    Глобальный минимум: f(x*) = 0 в точке x* = (1, ..., 1)
    """
    return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)


def _schaffer_f6_pair(x1, x2):
    s = x1**2 + x2**2
    return 0.5 + (np.sin(np.sqrt(s))**2 - 0.5) / (1 + 0.001 * s) ** 2


@count_calls
def expanded_schaffer_f6(x):
    """
    Expanded Schaffer's F6

    f(x) = Σ g(xi, x{i+1}) по циклу, где
    g(x, y) = 0.5 + (sin(sqrt(x²+y²))² - 0.5) / (1 + 0.001(x²+y²))²

    Область: xi ∈ [-100, 100]
    Глобальный минимум: f(x*) = 0 в точке x* = (0, ..., 0)
    """
    return np.sum([
        _schaffer_f6_pair(x[i], x[(i + 1) % len(x)])
        for i in range(len(x))
    ])


def _griewank_rosenbrock_pair(xi, xj):
    z = 100 * (xi**2 - xj)**2 + (xi - 1)**2
    return z**2 / 4000 - np.cos(z) + 1


@count_calls
def expanded_griewank_plus_rosenbrock(x):
    """
    Expanded Griewank plus Rosenbrock

    f(x) = Σ GR( RB(xi, x{i+1}) ) по циклу, где
    RB(xi, xj) = 100(xi² - xj)² + (xi - 1)²
    GR(z) = z²/4000 - cos(z) + 1

    Область: xi ∈ [-10, 10]
    Глобальный минимум: f(x*) = 0 в точке x* = (1, ..., 1)
    """
    return np.sum([
        _griewank_rosenbrock_pair(x[i], x[(i + 1) % len(x)])
        for i in range(len(x))
    ])


@count_calls
def levy(x):
    """
    Функция Леви

    Область: xi ∈ [-10, 10]
    Глобальный минимум: f(x*) = 0 в точке x* = (1, ..., 1)
    """
    w = 1 + (x - 1) / 4
    term1 = np.sin(np.pi * w[0]) ** 2
    term3 = (w[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[-1]) ** 2)
    wi = w[:-1]
    sum_term = np.sum((wi - 1) ** 2 * (1 + 10 * np.sin(np.pi * wi + 1) ** 2))
    return term1 + sum_term + term3


@count_calls
def dixonprice(x):
    """
    Функция Диксона-Прайса

    f(x) = (x1 - 1)² + Σ[i * (2xi² - x{i-1})²], i=2..n

    Область: xi ∈ [-10, 10]
    Глобальный минимум: f(x*) = 0
    """
    i = np.arange(2, len(x) + 1)
    term1 = (x[0] - 1) ** 2
    term2 = np.sum(i * (2 * x[1:] ** 2 - x[:-1]) ** 2)
    return term1 + term2


def _split3(x):
    n = len(x)
    a = n // 3
    b = 2 * n // 3
    return x[:a], x[a:b], x[b:]


def _validate_rotation_matrix(R, n):
    R = np.asarray(R, dtype=float)
    if R.shape != (n, n):
        raise ValueError(f'Rotation matrix must have shape {(n, n)}, got {R.shape}')
    return R


def _validate_shift(shift, n):
    shift = np.asarray(shift, dtype=float)
    if shift.shape != (n,):
        raise ValueError(f'Shift vector must have shape {(n,)}, got {shift.shape}')
    return shift


def _as_vector(x):
    return np.asarray(x, dtype=float)


@count_calls
def hybrid_function_1(x):
    """
    Hybrid Function 1 (Type V)

    f16(x) = BentCigar(x1) + Rastrigin(x2) + Schwefel 2.26(x3)

    Согласно статье:
    - x1*: (0, ..., 0)
    - x2*: (0, ..., 0)
    - x3*: (420.9687, ..., 420.9687)
    - f(x*) = 0

    В этой реализации x делится на 3 последовательных блока.
    """
    x = _as_vector(x)
    x1, x2, x3 = _split3(x)
    return bent_cigar(x1) + rastrigin(x2) + schwefel(x3)


@count_calls
def hybrid_function_2(x):
    """
    Hybrid Function 2 (Type V)

    f17(x) = Schwefel 2.2(x1) + Rastrigin(x2) + Griewank(x3)

    Согласно статье:
    - x1*: (0, ..., 0)
    - x2*: (0, ..., 0)
    - x3*: (0, ..., 0)
    - f(x*) = 0

    В этой реализации x делится на 3 последовательных блока.
    """
    x = _as_vector(x)
    x1, x2, x3 = _split3(x)
    return schwefel_22(x1) + rastrigin(x2) + griewank(x3)


@count_calls
def hybrid_function_3(x):
    """
    Hybrid Function 3 (Type V)

    f18(x) = Rosenbrock(x1) + Griewank(x2) + Discus(x3)

    Согласно статье:
    - x1*: (1, ..., 1)
    - x2*: (0, ..., 0)
    - x3*: (0, ..., 0)
    - f(x*) = 0

    В этой реализации x делится на 3 последовательных блока.
    """
    x = _as_vector(x)
    x1, x2, x3 = _split3(x)
    return rosenbrock(x1) + griewank(x2) + discus(x3)


@count_calls
def rotated_rastrigin(x, R):
    """
    Rotated Rastrigin Function

    f19(z) = Rastrigin(z), где z = R @ x

    Согласно статье:
    - глобальный минимум в x* = (0, ..., 0)
    - f(x*) = 0
    """
    x = _as_vector(x)
    R = _validate_rotation_matrix(R, len(x))
    z = R @ x
    return rastrigin(z)


@count_calls
def shifted_rastrigin(x, shift, old_optimum=None):
    """
    Shifted Rastrigin Function

    f20(z) = Rastrigin(z), где
    z = x - shift + old_optimum

    Для обычной Rastrigin old optimum = (0, ..., 0), поэтому
    old_optimum по умолчанию нулевой вектор.
    """
    x = _as_vector(x)
    n = len(x)
    shift = _validate_shift(shift, n)
    if old_optimum is None:
        old_optimum = np.zeros(n)
    old_optimum = _validate_shift(old_optimum, n)
    z = x - shift + old_optimum
    return rastrigin(z)


@count_calls
def rotated_griewank(x, R):
    """
    Rotated Griewank Function

    f21(z) = Griewank(z), где z = R @ x

    Согласно статье:
    - глобальный минимум в x* = (0, ..., 0)
    - f(x*) = 0
    """
    x = _as_vector(x)
    R = _validate_rotation_matrix(R, len(x))
    z = R @ x
    return griewank(z)


@count_calls
def shifted_griewank(x, shift, old_optimum=None):
    """
    Shifted Griewank Function

    f22(z) = Griewank(z), где
    z = x - shift + old_optimum

    Для обычной Griewank old optimum = (0, ..., 0), поэтому
    old_optimum по умолчанию нулевой вектор.
    """
    x = _as_vector(x)
    n = len(x)
    shift = _validate_shift(shift, n)
    if old_optimum is None:
        old_optimum = np.zeros(n)
    old_optimum = _validate_shift(old_optimum, n)
    z = x - shift + old_optimum
    return griewank(z)


@count_calls
def rotated_ackley(x, R):
    """
    Rotated Ackley Function

    f23(z) = Ackley(z), где z = R @ x

    Согласно статье:
    - глобальный минимум в x* = (0, ..., 0)
    - f(x*) = 0
    """
    x = _as_vector(x)
    R = _validate_rotation_matrix(R, len(x))
    z = R @ x
    return ackley(z)


@count_calls
def shifted_ackley(x, shift, old_optimum=None):
    """
    Shifted Ackley Function

    f24(z) = Ackley(z), где
    z = x - shift + old_optimum

    Для обычной Ackley old optimum = (0, ..., 0), поэтому
    old_optimum по умолчанию нулевой вектор.
    """
    x = _as_vector(x)
    n = len(x)
    shift = _validate_shift(shift, n)
    if old_optimum is None:
        old_optimum = np.zeros(n)
    old_optimum = _validate_shift(old_optimum, n)
    z = x - shift + old_optimum
    return ackley(z)
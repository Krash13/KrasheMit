#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/iostream.h>
#include <pybind11/stl.h>

namespace py = pybind11;

// ============================================================
//  Gray code utilities
// ============================================================

/// Двоичный код → код Грея
static inline uint64_t tc_to_gray_code(uint64_t n) noexcept {
    return n ^ (n >> 1);
}

/// Код Грея → двоичный (обратное преобразование)
static inline uint64_t gray_code_to_tc(uint64_t g) noexcept {
    uint64_t n = 0;
    for (; g; g >>= 1) n ^= g;
    return n;
}

// ============================================================
//  Генератор случайных чисел (thread-local Mersenne Twister)
// ============================================================

static thread_local std::mt19937_64 rng_engine{std::random_device{}()};

static inline double rand_uniform(double lo, double hi) {
    return std::uniform_real_distribution<double>{lo, hi}(rng_engine);
}

static inline int rand_int(int lo, int hi_inclusive) {
    return std::uniform_int_distribution<int>{lo, hi_inclusive}(rng_engine);
}

static inline uint64_t rand_uint64(uint64_t lo, uint64_t hi_inclusive) {
    return std::uniform_int_distribution<uint64_t>{lo, hi_inclusive}(rng_engine);
}

// ============================================================
//  Типы особей
// ============================================================

enum class IndividualType { Gray, Real };

using FuncT = std::function<double(const std::vector<double>&)>;

/// Базовый класс особи
struct Individual {
    std::vector<double> x_min, x_max;
    double f_value = std::numeric_limits<double>::infinity();
    int    ep_n    = 0;
    IndividualType itype;

    Individual(std::vector<double> xmin, std::vector<double> xmax, IndividualType t)
        : x_min(std::move(xmin)), x_max(std::move(xmax)), itype(t) {}

    virtual ~Individual() = default;
    virtual std::vector<double> real_x() const = 0;
    virtual std::shared_ptr<Individual> clone() const = 0;

    bool operator<(const Individual& o) const noexcept { return f_value < o.f_value; }
    bool operator>(const Individual& o) const noexcept { return f_value > o.f_value; }
    bool operator==(const Individual& o) const noexcept { return f_value == o.f_value; }
};

// ============================================================
//  GrayIndividual
// ============================================================

struct GrayIndividual : Individual {
    std::vector<int>      genes;  ///< Число бит на каждую координату
    std::vector<uint64_t> code;   ///< Код Грея по каждой координате
    std::vector<double>   steps;  ///< Шаг квантования по каждой координате

    /// Конструктор с вычислением функции
    GrayIndividual(
        std::vector<uint64_t> gray_code,
        const std::vector<double>& xmin,
        const std::vector<double>& xmax,
        const std::vector<int>&    genes_,
        const FuncT& func)
        : Individual(xmin, xmax, IndividualType::Gray),
          genes(genes_), code(std::move(gray_code))
    {
        _init_steps();
        f_value = func(real_x());
    }

    /// Конструктор с известным значением функции (без лишнего вызова)
    GrayIndividual(
        std::vector<uint64_t> gray_code,
        const std::vector<double>& xmin,
        const std::vector<double>& xmax,
        const std::vector<int>&    genes_,
        double f_val)
        : Individual(xmin, xmax, IndividualType::Gray),
          genes(genes_), code(std::move(gray_code))
    {
        _init_steps();
        f_value = f_val;
    }

    std::vector<double> real_x() const override {
        int dim = (int)genes.size();
        std::vector<double> rx(dim);
        for (int i = 0; i < dim; ++i)
            rx[i] = x_min[i] + steps[i] * (double)gray_code_to_tc(code[i]);
        return rx;
    }

    /// Позиция в целочисленном пространстве (decimal_x в Python)
    std::vector<uint64_t> decimal_x() const {
        int dim = (int)genes.size();
        std::vector<uint64_t> dec(dim);
        for (int i = 0; i < dim; ++i)
            dec[i] = gray_code_to_tc(code[i]);
        return dec;
    }

    /// Создать особь из целочисленных координат (generate_from_decimal в Python)
    static std::shared_ptr<GrayIndividual> from_decimal(
        const std::vector<uint64_t>& decimal,
        const std::vector<double>&   xmin,
        const std::vector<double>&   xmax,
        const std::vector<int>&      genes_,
        const FuncT& func)
    {
        int dim = (int)genes_.size();
        std::vector<uint64_t> gc(dim);
        for (int i = 0; i < dim; ++i) {
            uint64_t maxval = (1ULL << genes_[i]) - 1;
            gc[i] = tc_to_gray_code(std::min(decimal[i], maxval));
        }
        return std::make_shared<GrayIndividual>(gc, xmin, xmax, genes_, func);
    }

    std::shared_ptr<Individual> clone() const override {
        auto p = std::make_shared<GrayIndividual>(code, x_min, x_max, genes, f_value);
        p->ep_n = ep_n;
        return p;
    }

    /// Мутация: перевернуть до max_mutation бит в конкатенированной битовой строке
    std::shared_ptr<GrayIndividual> mutate(int max_mutation, const FuncT& func) const {
        int n = std::max(0, max_mutation - ep_n);
        if (n == 0) {
            // Без изменений — переоцениваем функцию с актуальным вызовом
            auto p = std::make_shared<GrayIndividual>(code, x_min, x_max, genes, func);
            p->ep_n = ep_n;
            return p;
        }
        // Построить плоскую битовую строку
        int total_bits = 0;
        for (int g : genes) total_bits += g;

        std::vector<uint8_t> bits(total_bits);
        {
            int pos = 0;
            for (int i = 0; i < (int)genes.size(); ++i)
                for (int b = genes[i] - 1; b >= 0; --b)
                    bits[pos++] = (uint8_t)((code[i] >> b) & 1);
        }
        // Выбрать n случайных позиций без повторений (Fisher-Yates на prefix)
        std::vector<int> positions(total_bits);
        std::iota(positions.begin(), positions.end(), 0);
        int flips = std::min(n, total_bits);
        for (int i = 0; i < flips; ++i) {
            int j = rand_int(i, total_bits - 1);
            std::swap(positions[i], positions[j]);
            bits[positions[i]] ^= 1;
        }
        // Восстановить код из битовой строки
        std::vector<uint64_t> new_code(genes.size(), 0);
        {
            int pos = 0;
            for (int i = 0; i < (int)genes.size(); ++i) {
                uint64_t v = 0;
                for (int b = genes[i] - 1; b >= 0; --b)
                    v |= ((uint64_t)bits[pos++] << b);
                new_code[i] = v;
            }
        }
        auto p = std::make_shared<GrayIndividual>(new_code, x_min, x_max, genes, func);
        p->ep_n = ep_n;
        return p;
    }

    /// Двухточечный кроссовер над конкатенированной битовой строкой
    static std::pair<std::shared_ptr<GrayIndividual>, std::shared_ptr<GrayIndividual>>
    crossover(const GrayIndividual& a, const GrayIndividual& b, const FuncT& func) {
        int total_bits = 0;
        for (int g : a.genes) total_bits += g;

        auto to_bits = [&](const GrayIndividual& ind) {
            std::vector<uint8_t> bits(total_bits);
            int pos = 0;
            for (int i = 0; i < (int)ind.genes.size(); ++i)
                for (int bit = ind.genes[i] - 1; bit >= 0; --bit)
                    bits[pos++] = (uint8_t)((ind.code[i] >> bit) & 1);
            return bits;
        };

        auto bits_a = to_bits(a);
        auto bits_b = to_bits(b);

        int k1, k2;
        if (total_bits <= 2) {
            k1 = 0; k2 = total_bits;
        } else {
            k1 = rand_int(1, total_bits - 2);
            k2 = rand_int(1, total_bits - 2);
            while (k2 == k1) k2 = rand_int(1, total_bits - 2);
            if (k1 > k2) std::swap(k1, k2);
        }

        std::vector<uint8_t> nb1(total_bits), nb2(total_bits);
        for (int i = 0; i < total_bits; ++i) {
            nb1[i] = (i >= k1 && i < k2) ? bits_b[i] : bits_a[i];
            nb2[i] = (i >= k1 && i < k2) ? bits_a[i] : bits_b[i];
        }

        auto bits_to_ind = [&](const std::vector<uint8_t>& bits) {
            std::vector<uint64_t> gc(a.genes.size(), 0);
            int pos = 0;
            for (int i = 0; i < (int)a.genes.size(); ++i) {
                uint64_t v = 0;
                for (int bit = a.genes[i] - 1; bit >= 0; --bit)
                    v |= ((uint64_t)bits[pos++] << bit);
                gc[i] = v;
            }
            return std::make_shared<GrayIndividual>(gc, a.x_min, a.x_max, a.genes, func);
        };

        return {bits_to_ind(nb1), bits_to_ind(nb2)};
    }

private:
    void _init_steps() {
        int dim = (int)genes.size();
        steps.resize(dim);
        for (int i = 0; i < dim; ++i)
            steps[i] = (x_max[i] - x_min[i]) / (double)((1ULL << genes[i]) - 1);
    }
};

// ============================================================
//  RealIndividual
// ============================================================

struct RealIndividual : Individual {
    std::vector<double> x;

    RealIndividual(
        std::vector<double> x_,
        const std::vector<double>& xmin,
        const std::vector<double>& xmax,
        const FuncT& func)
        : Individual(xmin, xmax, IndividualType::Real), x(std::move(x_))
    {
        f_value = func(x);
    }

    RealIndividual(
        std::vector<double> x_,
        const std::vector<double>& xmin,
        const std::vector<double>& xmax,
        double f_val)
        : Individual(xmin, xmax, IndividualType::Real), x(std::move(x_))
    {
        f_value = f_val;
    }

    std::vector<double> real_x() const override { return x; }

    std::shared_ptr<Individual> clone() const override {
        auto p = std::make_shared<RealIndividual>(x, x_min, x_max, f_value);
        p->ep_n = ep_n;
        return p;
    }

    void update_f(const FuncT& func) { f_value = func(x); }

    /// Мутация особи на месте (mutation в Python)
    void mutation(const FuncT& func, double pmax) {
        ep_n += 1;
        int dim = (int)x.size();
        for (int i = 0; i < dim; ++i) {
            double perturb = pmax * rand_uniform(-std::abs(x[i]), std::abs(x[i])) / ep_n;
            x[i] = std::clamp(x[i] + perturb, x_min[i], x_max[i]);
        }
        update_f(func);
    }

    /// BLX-alpha кроссовер (crossover в Python)
    static std::shared_ptr<RealIndividual> crossover(
        const RealIndividual& a, const RealIndividual& b,
        double alpha,
        const std::vector<double>& xmin,
        const std::vector<double>& xmax,
        const FuncT& func)
    {
        int dim = (int)a.x.size();
        std::vector<double> new_x(dim);
        for (int i = 0; i < dim; ++i) {
            double lo = std::min(a.x[i], b.x[i]);
            double hi = std::max(a.x[i], b.x[i]);
            double I  = hi - lo;
            new_x[i]  = std::clamp(rand_uniform(lo - I * alpha, hi + I * alpha),
                                   xmin[i], xmax[i]);
        }
        return std::make_shared<RealIndividual>(std::move(new_x), xmin, xmax, func);
    }
};

// ============================================================
//  Country
// ============================================================

struct Country {
    std::vector<std::shared_ptr<Individual>> population;
    std::vector<double> x_min, x_max;
    std::vector<int>    genes;
    FuncT               f;
    int                 N;
    IndividualType      itype;

    int      action = -1;        ///< -1 = не выбрано
    Country* ally   = nullptr;
    Country* enemy  = nullptr;

    Country(int N_,
            const std::vector<double>& xmin,
            const std::vector<double>& xmax,
            const FuncT& func,
            IndividualType it,
            const std::vector<int>& genes_ = {})
        : x_min(xmin), x_max(xmax), genes(genes_), f(func), N(N_), itype(it)
    {
        int dim = (int)xmin.size();
        population.reserve(N);

        if (itype == IndividualType::Gray) {
            // Локальные границы в пространстве целых чисел
            std::vector<uint64_t> lmin(dim), lmax(dim);
            for (int d = 0; d < dim; ++d) {
                uint64_t maxval = (1ULL << genes[d]) - 1;
                lmin[d] = rand_uint64(0, maxval - 1);
                lmax[d] = rand_uint64(lmin[d] + 1, maxval);
            }
            for (int i = 0; i < N; ++i) {
                std::vector<uint64_t> dec(dim);
                for (int d = 0; d < dim; ++d)
                    dec[d] = rand_uint64(lmin[d], lmax[d]);
                population.push_back(GrayIndividual::from_decimal(dec, xmin, xmax, genes, f));
            }
        } else {
            // Локальные вещественные границы
            std::vector<double> lmin(dim), lmax(dim);
            for (int d = 0; d < dim; ++d) {
                lmin[d] = rand_uniform(xmin[d], xmax[d]);
                lmax[d] = rand_uniform(lmin[d], xmax[d]);
            }
            for (int i = 0; i < N; ++i) {
                std::vector<double> x(dim);
                for (int d = 0; d < dim; ++d)
                    x[d] = rand_uniform(lmin[d], lmax[d]);
                population.push_back(std::make_shared<RealIndividual>(x, xmin, xmax, f));
            }
        }
        sort_population();
    }

    bool empty() const noexcept { return population.empty(); }
    int  size()  const noexcept { return (int)population.size(); }

    void sort_population() {
        std::sort(population.begin(), population.end(),
                  [](const auto& a, const auto& b) { return a->f_value < b->f_value; });
    }

    double best_f() const noexcept {
        return population.empty() ? std::numeric_limits<double>::infinity()
                                  : population[0]->f_value;
    }

    double avg_f() const noexcept {
        if (population.empty()) return std::numeric_limits<double>::infinity();
        double s = 0.0;
        for (const auto& ind : population) s += ind->f_value;
        return s / (double)population.size();
    }

    // ---- Выбор действия ----

    void select_action(std::vector<Country*>& all_countries) {
        action = rand_int(0, 3);
        if (action == 1) {  // trade — нужен союзник
            std::vector<Country*> candidates;
            for (auto* c : all_countries)
                if (c->action == -1 && c != this) candidates.push_back(c);
            if (!candidates.empty()) {
                auto* chosen = candidates[rand_int(0, (int)candidates.size() - 1)];
                ally = chosen;
                chosen->action = 1;
                chosen->ally   = this;
            } else {
                action = (rand_int(0, 1) == 0) ? 0 : 3;
            }
        } else if (action == 2) {  // war — нужен противник
            std::vector<Country*> candidates;
            for (auto* c : all_countries)
                if (c->action == -1 && c != this) candidates.push_back(c);
            if (!candidates.empty()) {
                auto* chosen = candidates[rand_int(0, (int)candidates.size() - 1)];
                enemy = chosen;
                chosen->action = 2;
                chosen->enemy  = this;
            } else {
                action = (rand_int(0, 1) == 0) ? 0 : 3;
            }
        }
    }

    // ---- Действие 0: движение (PSO-подобное) ----

    void do_motion() {
        if (population.empty()) { action = -1; return; }

        if (itype == IndividualType::Gray) {
            auto best_dec = std::static_pointer_cast<GrayIndividual>(population[0])->decimal_x();
            for (int i = 1; i < size(); ++i) {
                auto ind = std::static_pointer_cast<GrayIndividual>(population[i]);
                auto dec = ind->decimal_x();
                double r = rand_uniform(0.0, 2.0);
                std::vector<uint64_t> new_dec(genes.size());
                for (int d = 0; d < (int)genes.size(); ++d) {
                    int64_t diff = (int64_t)best_dec[d] - (int64_t)dec[d];
                    int64_t nd   = (int64_t)dec[d] + (int64_t)(r * (double)diff);
                    uint64_t maxval = (1ULL << genes[d]) - 1;
                    new_dec[d] = (uint64_t)std::clamp(nd, (int64_t)0, (int64_t)maxval);
                }
                population[i] = GrayIndividual::from_decimal(new_dec, x_min, x_max, genes, f);
            }
        } else {
            const auto& best_x = std::static_pointer_cast<RealIndividual>(population[0])->x;
            for (int i = 1; i < size(); ++i) {
                auto ind = std::static_pointer_cast<RealIndividual>(population[i]);
                int dim  = (int)ind->x.size();
                for (int d = 0; d < dim; ++d) {
                    double r = rand_uniform(0.0, 2.0);
                    ind->x[d] = std::clamp(ind->x[d] + r * (best_x[d] - ind->x[d]),
                                           x_min[d], x_max[d]);
                }
                ind->update_f(f);
            }
        }
        sort_population();
        action = -1;
    }

    // ---- Действие 3: эпидемия ----

    void do_epidemic(double elite_frac, double dead_frac, double pmax_real) {
        int max_mut_gray = (itype == IndividualType::Gray) ? std::max(1, (int)pmax_real) : 0;
        int n       = size();
        int n_elite = (int)std::ceil(elite_frac * n);
        int n_dead  = (int)std::ceil(dead_frac  * n);

        if (n_dead >= n) { population.clear(); action = -1; return; }
        if (n_dead > 0)
            population.erase(population.end() - n_dead, population.end());

        for (int i = n_elite; i < size(); ++i) {
            if (itype == IndividualType::Gray) {
                auto ind = std::static_pointer_cast<GrayIndividual>(population[i]);
                population[i] = ind->mutate(max_mut_gray, f);
            } else {
                auto ind = std::static_pointer_cast<RealIndividual>(population[i]);
                ind->mutation(f, pmax_real);
            }
        }
        sort_population();
        action = -1;
    }

    // ---- Размножение ----

    void reproduction(int n_min, int n_max,
                      double p_min, double p_max,
                      double f_min, double f_max,
                      int ti, int t_max) {
        if (size() < 2) return;
        double avg   = avg_f();
        double n_frac = (f_max - avg) / (f_max - f_min);
        int n = std::clamp((int)std::ceil((n_max - n_min) * n_frac + n_min), n_min, n_max);

        if (itype == IndividualType::Gray) {
            for (int i = 0; i < n; ++i) {
                int k1 = rand_int(0, size() - 1);
                int k2 = k1;
                while (k2 == k1) k2 = rand_int(0, size() - 1);
                auto& a = *std::static_pointer_cast<GrayIndividual>(population[k1]);
                auto& b = *std::static_pointer_cast<GrayIndividual>(population[k2]);
                auto [c1, c2] = GrayIndividual::crossover(a, b, f);
                population.push_back(std::move(c1));
                population.push_back(std::move(c2));
            }
        } else {
            double p = std::clamp(
                (p_max - p_min) * (1.0 - (double)ti / t_max) *
                (avg - f_min) / (f_max - f_min) + p_min,
                p_min, p_max);
            for (int i = 0; i < 2 * n; ++i) {
                int k1 = rand_int(0, size() - 1);
                int k2 = k1;
                while (k2 == k1) k2 = rand_int(0, size() - 1);
                auto& a = *std::static_pointer_cast<RealIndividual>(population[k1]);
                auto& b = *std::static_pointer_cast<RealIndividual>(population[k2]);
                population.push_back(RealIndividual::crossover(a, b, p, x_min, x_max, f));
            }
        }
        sort_population();
    }

    // ---- Вымирание ----

    void extinction(int m_min, int m_max, double f_min, double f_max) {
        double avg = avg_f();
        int m = std::clamp(
            (int)((m_max - m_min) * (avg - f_min) / (f_max - f_min) + m_min),
            m_min, m_max);
        if (m >= size()) { population.clear(); return; }
        population.erase(population.end() - m, population.end());
    }

    void truncate(int max_size) {
        if (size() > max_size) population.resize(max_size);
    }

    // ---- Конвертация типа особей при необходимости ----

    void update_individual_type() {
        int dim = (int)x_min.size();
        for (auto& ind : population) {
            if (ind->itype == itype) continue;
            if (itype == IndividualType::Real) {
                // Gray -> Real
                auto rx   = ind->real_x();
                auto ni   = std::make_shared<RealIndividual>(rx, x_min, x_max, ind->f_value);
                ni->ep_n  = ind->ep_n;
                ind       = ni;
            } else {
                // Real -> Gray (квантование)
                auto rx = ind->real_x();
                std::vector<uint64_t> gc(dim);
                for (int d = 0; d < dim; ++d) {
                    double step    = (x_max[d] - x_min[d]) / (double)((1ULL << genes[d]) - 1);
                    int64_t v      = (int64_t)std::round((rx[d] - x_min[d]) / step);
                    uint64_t maxv  = (1ULL << genes[d]) - 1;
                    gc[d] = tc_to_gray_code((uint64_t)std::clamp(v, (int64_t)0, (int64_t)maxv));
                }
                auto ni  = std::make_shared<GrayIndividual>(gc, x_min, x_max, genes, ind->f_value);
                ni->ep_n = ind->ep_n;
                ind      = ni;
            }
        }
    }

    // ---- Статические парные операции ----

    /// Торговля: обмен k случайными особями между союзниками
    static void do_trade(Country& c1, Country& c2, int k) {
        int actual_k = k;
        if (c1.size() <= k || c2.size() <= k)
            actual_k = std::min(c1.size(), c2.size()) / 2;
        if (actual_k == 0) {
            c1.action = -1; c2.action = -1; c1.ally = nullptr; c2.ally = nullptr;
            return;
        }
        auto pick_indices = [](int sz, int cnt) {
            std::vector<int> idx(sz);
            std::iota(idx.begin(), idx.end(), 0);
            for (int i = 0; i < cnt; ++i) {
                int j = rand_int(i, sz - 1);
                std::swap(idx[i], idx[j]);
            }
            idx.resize(cnt);
            return idx;
        };
        auto remove_by_idx = [](std::vector<std::shared_ptr<Individual>>& pop,
                                std::vector<int> idx) {
            std::sort(idx.begin(), idx.end(), std::greater<int>());
            for (int i : idx) pop.erase(pop.begin() + i);
        };

        auto idx1 = pick_indices(c1.size(), actual_k);
        auto idx2 = pick_indices(c2.size(), actual_k);

        std::vector<std::shared_ptr<Individual>> t1, t2;
        for (int i : idx1) t1.push_back(c1.population[i]->clone());
        for (int i : idx2) t2.push_back(c2.population[i]->clone());

        remove_by_idx(c1.population, idx1);
        remove_by_idx(c2.population, idx2);
        for (auto& t : t2) c1.population.push_back(t);
        for (auto& t : t1) c2.population.push_back(t);

        c1.update_individual_type(); c2.update_individual_type();
        c1.sort_population();        c2.sort_population();
        c1.action = -1; c2.action = -1; c1.ally = nullptr; c2.ally = nullptr;
    }

    /// Война: попарное сравнение l особей, победитель забирает всё
    static void do_war(Country& c1, Country& c2, int l) {
        int actual_l = l;
        if (c1.size() <= l || c2.size() <= l)
            actual_l = std::min(c1.size(), c2.size());
        if (actual_l == 0) {
            c1.action = -1; c2.action = -1; c1.enemy = nullptr; c2.enemy = nullptr;
            return;
        }
        auto pick_indices = [](int sz, int cnt) {
            std::vector<int> idx(sz);
            std::iota(idx.begin(), idx.end(), 0);
            for (int i = 0; i < cnt; ++i) {
                int j = rand_int(i, sz - 1);
                std::swap(idx[i], idx[j]);
            }
            idx.resize(cnt);
            return idx;
        };
        auto remove_by_idx = [](std::vector<std::shared_ptr<Individual>>& pop,
                                std::vector<int> idx) {
            std::sort(idx.begin(), idx.end(), std::greater<int>());
            for (int i : idx) pop.erase(pop.begin() + i);
        };

        auto idx1 = pick_indices(c1.size(), actual_l);
        auto idx2 = pick_indices(c2.size(), actual_l);

        std::vector<std::shared_ptr<Individual>> war1, war2;
        for (int i : idx1) war1.push_back(c1.population[i]->clone());
        for (int i : idx2) war2.push_back(c2.population[i]->clone());

        remove_by_idx(c1.population, idx1);
        remove_by_idx(c2.population, idx2);

        int wins1 = 0, wins2 = 0;
        for (int i = 0; i < actual_l; ++i) {
            if (*war1[i] > *war2[i]) ++wins1;
            else if (*war2[i] > *war1[i]) ++wins2;
        }

        if (wins1 > wins2) {
            for (auto& w : war1) c1.population.push_back(w);
            for (auto& w : war2) c1.population.push_back(w);
        } else if (wins2 > wins1) {
            for (auto& w : war1) c2.population.push_back(w);
            for (auto& w : war2) c2.population.push_back(w);
        } else {
            for (auto& w : war1) c1.population.push_back(w);
            for (auto& w : war2) c2.population.push_back(w);
        }

        c1.update_individual_type(); c2.update_individual_type();
        c1.sort_population();        c2.sort_population();
        c1.action = -1; c2.action = -1; c1.enemy = nullptr; c2.enemy = nullptr;
    }
};

// ============================================================
//  Результат оптимизации
// ============================================================

struct OptResult {
    std::vector<double> x;    ///< Лучшее найденное решение
    double              f;    ///< Значение целевой функции
    int                 iterations; ///< Число выполненных итераций
};

// ============================================================
//  CountriesAlgorithm
// ============================================================

class CountriesAlgorithm {
public:

    /// Параметры алгоритма (соответствуют __init__ Python-версии)
    struct Params {
        std::vector<double> x_min, x_max;
        std::vector<int>    genes;           ///< Число бит на координату (только для Gray)
        double p_min        = 0.1;           ///< Мин. параметр BLX-alpha
        double p_max        = 0.5;           ///< Макс. параметр BLX-alpha
        int    M            = 10;            ///< Число стран
        int    N            = 20;            ///< Особей в стране
        int    n_min        = 1;             ///< Мин. число скрещиваний
        int    n_max        = 5;             ///< Макс. число скрещиваний
        int    m_min        = 1;             ///< Мин. число вымираний
        int    m_max        = 3;             ///< Макс. число вымираний
        int    k            = 3;             ///< Торговля: число обмениваемых особей
        int    l            = 3;             ///< Война: число участников с каждой стороны
        double ep_elite     = 0.2;           ///< Эпидемия: доля элиты
        double ep_dead      = 0.3;           ///< Эпидемия: доля умерших
        int    max_mutation = 3;             ///< Макс. мутаций (для Gray)
        int    tmax         = 1000;          ///< Максимум итераций
        double gray_percent = 0.5;           ///< Доля Gray-стран
        bool   printing     = true;         ///< Печатать прогресс
    };

    explicit CountriesAlgorithm(FuncT func, Params params)
        : f_(std::move(func)), p_(std::move(params))
    {
        int gray_M = (int)(p_.gray_percent * p_.M);
        int real_M = p_.M - gray_M;
        countries_.reserve(p_.M);
        for (int i = 0; i < gray_M; ++i)
            countries_.push_back(std::make_unique<Country>(
                p_.N, p_.x_min, p_.x_max, f_, IndividualType::Gray, p_.genes));
        for (int i = 0; i < real_M; ++i)
            countries_.push_back(std::make_unique<Country>(
                p_.N, p_.x_min, p_.x_max, f_, IndividualType::Real, p_.genes));
    }

    /// Запустить алгоритм, вернуть лучший результат
    OptResult run() {
        OptResult best{};
        best.f          = std::numeric_limits<double>::infinity();
        best.iterations = 0;

        for (int ti = 1; ti <= p_.tmax; ++ti) {

            // 1. Каждая страна без действия выбирает его
            {
                std::vector<Country*> ptrs;
                ptrs.reserve(countries_.size());
                for (auto& c : countries_) ptrs.push_back(c.get());
                for (auto* c : ptrs)
                    if (c->action == -1) c->select_action(ptrs);
            }

            // 2. Выполнить действия
            int cnt_motion=0, cnt_trade=0, cnt_war=0, cnt_epi=0;
            double max_mut_gray_d = (1.0 - (double)ti / p_.tmax) * p_.max_mutation;

            for (auto& c : countries_) {
                int act = c->action;
                if (act == 0) {
                    ++cnt_motion;
                    c->do_motion();
                } else if (act == 1 && c->ally != nullptr) {
                    ++cnt_trade;
                    Country::do_trade(*c, *c->ally, p_.k);
                } else if (act == 2 && c->enemy != nullptr) {
                    ++cnt_war;
                    Country::do_war(*c, *c->enemy, p_.l);
                } else if (act == 3) {
                    ++cnt_epi;
                    // Gray: max_mutation уменьшается линейно; Real: pmax = p_max
                    double pmax = (c->itype == IndividualType::Gray)
                                    ? max_mut_gray_d
                                    : p_.p_max;
                    c->do_epidemic(p_.ep_elite, p_.ep_dead, pmax);
                }
            }

            // 3. Удалить пустые страны
            _remove_empty();
            if (countries_.empty()) break;

            // 4. Сортировать по avg_f
            std::sort(countries_.begin(), countries_.end(),
                      [](const auto& a, const auto& b) { return a->avg_f() < b->avg_f(); });

            double f_min = countries_.front()->avg_f();
            double f_max = countries_.back()->avg_f();

            if (f_min == f_max) {
                // Полная сходимость
                std::sort(countries_.begin(), countries_.end(),
                          [](const auto& a, const auto& b) { return a->best_f() < b->best_f(); });
                best.x          = countries_[0]->population[0]->real_x();
                best.f          = countries_[0]->population[0]->f_value;
                best.iterations = ti;
                return best;
            }

            // 5. Размножение + вымирание
            std::vector<std::shared_ptr<Individual>> e_individuals;
            for (auto& c : countries_) {
                if (c->size() == 1) {
                    e_individuals.push_back(c->population[0]);
                    continue;
                }
                c->reproduction(p_.n_min, p_.n_max, p_.p_min, p_.p_max,
                                f_min, f_max, ti, p_.tmax);
                c->extinction(p_.m_min, p_.m_max, f_min, f_max);
            }

            _remove_empty();

            // 6. Перераспределить одиночные особи
            if (!countries_.empty()) {
                for (auto& ind : e_individuals)
                    _add_individual_to_random_country(ind);
            }

            // 7. Усечь популяции
            for (auto& c : countries_) c->truncate(2 * p_.N);

            // 8. Сортировать по best_f и обновить результат
            std::sort(countries_.begin(), countries_.end(),
                      [](const auto& a, const auto& b) { return a->best_f() < b->best_f(); });

            if (countries_.empty()) break;

            best.x          = countries_[0]->population[0]->real_x();
            best.f          = countries_[0]->population[0]->f_value;
            best.iterations = ti;

            if (p_.printing) {
                py::print(
                    ti, ") f=", best.f,
                    py::arg("flush") = true
                );
            }
        }

        if (best.iterations == 0 && !countries_.empty() && !countries_[0]->population.empty()) {
            best.x = countries_[0]->population[0]->real_x();
            best.f = countries_[0]->population[0]->f_value;
            best.iterations = p_.tmax;
        }
        return best;
    }

private:
    FuncT f_;
    Params p_;
    std::vector<std::unique_ptr<Country>> countries_;

    void _remove_empty() {
        countries_.erase(
            std::remove_if(countries_.begin(), countries_.end(),
                           [](const auto& c) { return c->empty(); }),
            countries_.end());
    }

    void _add_individual_to_random_country(const std::shared_ptr<Individual>& ind) {
        if (countries_.empty()) return;
        auto& rc  = countries_[rand_int(0, (int)countries_.size() - 1)];
        int   dim = (int)rc->x_min.size();
        std::shared_ptr<Individual> converted;
        if (ind->itype == rc->itype) {
            converted = ind->clone();
        } else if (rc->itype == IndividualType::Real) {
            auto rx   = ind->real_x();
            auto ni   = std::make_shared<RealIndividual>(rx, rc->x_min, rc->x_max, ind->f_value);
            ni->ep_n  = ind->ep_n;
            converted = ni;
        } else {
            auto rx = ind->real_x();
            std::vector<uint64_t> gc(dim);
            for (int d = 0; d < dim; ++d) {
                double   step = (rc->x_max[d] - rc->x_min[d]) / (double)((1ULL << rc->genes[d]) - 1);
                int64_t  v    = (int64_t)std::round((rx[d] - rc->x_min[d]) / step);
                uint64_t maxv = (1ULL << rc->genes[d]) - 1;
                gc[d] = tc_to_gray_code((uint64_t)std::clamp(v, (int64_t)0, (int64_t)maxv));
            }
            auto ni  = std::make_shared<GrayIndividual>(gc, rc->x_min, rc->x_max, rc->genes, ind->f_value);
            ni->ep_n = ind->ep_n;
            converted = ni;
        }
        rc->population.push_back(converted);
        rc->sort_population();
    }
};


py::dict run_countries_algorithm_pyfunc(
    py::function py_f,
    const std::vector<double>& x_min,
    const std::vector<double>& x_max,
    const std::vector<int>& genes,
    double p_min,
    double p_max,
    int M,
    int N,
    int n_min,
    int n_max,
    int m_min,
    int m_max,
    int k,
    int l,
    double ep_elite,
    double ep_dead,
    int max_mutation,
    int tmax,
    double gray_percent,
    bool printing = true
) {
    FuncT f = [py_f](const std::vector<double>& x) -> double {
        py::gil_scoped_acquire gil;
        py::object result = py_f(x);
        return result.cast<double>();
    };

    CountriesAlgorithm::Params params;
    params.x_min        = x_min;
    params.x_max        = x_max;
    params.genes        = genes;
    params.p_min        = p_min;
    params.p_max        = p_max;
    params.M            = M;
    params.N            = N;
    params.n_min        = n_min;
    params.n_max        = n_max;
    params.m_min        = m_min;
    params.m_max        = m_max;
    params.k            = k;
    params.l            = l;
    params.ep_elite     = ep_elite;
    params.ep_dead      = ep_dead;
    params.max_mutation = max_mutation;
    params.tmax         = tmax;
    params.gray_percent = gray_percent;
    params.printing     = printing;

    CountriesAlgorithm algo(f, params);
    OptResult result = algo.run();

    py::dict out;
    out["x"] = result.x;
    out["f"] = result.f;
    out["iterations"] = result.iterations;
    return out;
}

PYBIND11_MODULE(ico, m) {
    m.def(
        "run_countries_algorithm_pyfunc",
        &run_countries_algorithm_pyfunc,
        py::arg("f"),
        py::arg("x_min"),
        py::arg("x_max"),
        py::arg("genes"),
        py::arg("p_min"),
        py::arg("p_max"),
        py::arg("M"),
        py::arg("N"),
        py::arg("n_min"),
        py::arg("n_max"),
        py::arg("m_min"),
        py::arg("m_max"),
        py::arg("k"),
        py::arg("l"),
        py::arg("ep_elite"),
        py::arg("ep_dead"),
        py::arg("max_mutation"),
        py::arg("tmax"),
        py::arg("gray_percent"),
        py::arg("printing") = false,
        py::call_guard<
            py::scoped_ostream_redirect,
            py::scoped_estream_redirect
        >()
    );
}
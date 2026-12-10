#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "creditmc/engine.hpp"

using Catch::Matchers::WithinRel;
using namespace creditmc;

namespace {

// A retail-style portfolio: PDs from 0.5% to 10%, with the Basel "other retail" correlation, which falls as
// PD rises (from 16% for very safe loans towards 3% for very risky ones). Every loan has exposure 1, LGD 45%.
Portfolio retail_portfolio(std::size_t n) {
    Portfolio p;
    for (std::size_t i = 0; i < n; ++i) {
        const double pd = 0.005 + 0.095 * static_cast<double>(i) / static_cast<double>(n - 1);
        const double weight = (1.0 - std::exp(-35.0 * pd)) / (1.0 - std::exp(-35.0));
        p.pd.push_back(pd);
        p.ead.push_back(1.0);
        p.lgd.push_back(0.45);
        p.rho_per_loan.push_back(0.03 * weight + 0.16 * (1.0 - weight));
    }
    p.rho = 0.5;  // ignored: rho_per_loan is set
    return p;
}

double empirical_quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(q * static_cast<double>(v.size()))];
}

double mean(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

// The infinitely granular (Basel IRB) tail loss for loans with their own correlations:
// the sum over loans of EAD * LGD * Phi((Phi^-1(PD) + sqrt(rho) * Phi^-1(q)) / sqrt(1 - rho)).
double asymptotic_var(const Portfolio& p, double confidence) {
    double total = 0.0;
    for (std::size_t i = 0; i < p.pd.size(); ++i) {
        total += p.ead[i] * irb_asymptotic_loss(p.pd[i], p.lgd[i], p.rho_per_loan[i], confidence);
    }
    return total;
}

}  // namespace

TEST_CASE("a per-loan correlation list equal to the scalar gives identical losses", "[per_loan_rho]") {
    Portfolio scalar = retail_portfolio(60);
    scalar.rho_per_loan.clear();
    scalar.rho = 0.12;
    Portfolio listed = scalar;
    listed.rho_per_loan.assign(60, 0.12);
    listed.rho = 0.99;  // must be ignored once the list is given
    CHECK(simulate_losses(scalar, 4000, 5) == simulate_losses(listed, 4000, 5));
}

TEST_CASE("per-loan correlation is validated", "[per_loan_rho][validation]") {
    SECTION("wrong length") {
        Portfolio p = retail_portfolio(10);
        p.rho_per_loan.pop_back();
        CHECK_THROWS_AS(simulate_losses(p, 100, 1), std::invalid_argument);
    }
    SECTION("an entry outside (0, 1)") {
        Portfolio p = retail_portfolio(10);
        p.rho_per_loan[3] = 0.0;
        CHECK_THROWS_AS(simulate_losses(p, 100, 1), std::invalid_argument);
        p.rho_per_loan[3] = 1.0;
        CHECK_THROWS_AS(simulate_losses(p, 100, 1), std::invalid_argument);
    }
    SECTION("the scalar is not checked when a list is given, but is checked when there is none") {
        Portfolio p = retail_portfolio(10);
        p.rho = 7.0;
        CHECK_NOTHROW(simulate_losses(p, 100, 1));
        p.rho_per_loan.clear();
        CHECK_THROWS_AS(simulate_losses(p, 100, 1), std::invalid_argument);
    }
}

TEST_CASE("results with per-loan correlation do not depend on the thread count", "[per_loan_rho][threads]") {
    const Portfolio p = retail_portfolio(80);
    CHECK(simulate_losses(p, 5000, 9, 1) == simulate_losses(p, 5000, 9, 4));
}

TEST_CASE("expected loss does not depend on the correlations", "[per_loan_rho][statistics]") {
    const Portfolio p = retail_portfolio(500);
    double expected = 0.0;
    for (std::size_t i = 0; i < p.pd.size(); ++i) expected += p.pd[i] * p.ead[i] * p.lgd[i];
    CHECK_THAT(mean(simulate_losses(p, 100000, 42)), WithinRel(expected, 0.02));
}

TEST_CASE("the 99% tail of a mixed-correlation retail portfolio matches the closed-form Basel sum", "[per_loan_rho][statistics]") {
    // With many small loans the idiosyncratic risk diversifies away, so the simulated 99% loss should be close to
    // the infinitely granular formula applied loan by loan. This fails if a loan's own correlation is not used.
    const Portfolio p = retail_portfolio(2000);
    const double simulated = empirical_quantile(simulate_losses(p, 100000, 2024), 0.99);
    CHECK_THAT(simulated, WithinRel(asymptotic_var(p, 0.99), 0.05));
}

TEST_CASE("higher correlation fattens the tail without changing the mean", "[per_loan_rho][statistics]") {
    Portfolio low = retail_portfolio(400), high = low;
    low.rho_per_loan.assign(400, 0.04);
    high.rho_per_loan.assign(400, 0.25);
    const auto low_losses = simulate_losses(low, 60000, 3);
    const auto high_losses = simulate_losses(high, 60000, 3);
    CHECK_THAT(mean(low_losses), WithinRel(mean(high_losses), 0.03));
    CHECK(empirical_quantile(high_losses, 0.99) > 1.3 * empirical_quantile(low_losses, 0.99));
}
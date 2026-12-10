#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace creditmc {

struct Portfolio {
    std::vector<double> pd;   // probability of default per obligor
    std::vector<double> ead;  // exposure at default
    std::vector<double> lgd;  // loss given default
    double rho;               // asset correlation
    // Optional: one asset correlation per obligor. If not empty it must have the same length as pd, and it
    // replaces `rho` (which is then ignored). Basel retail correlations, for example, depend on each PD.
    std::vector<double> rho_per_loan;
};

// Standard normal CDF: P(Z <= x).
double norm_cdf(double x);

// Standard normal density.
double norm_pdf(double x);

// Inverse standard normal CDF: Acklam's approximation followed by one Halley
// refinement step, accurate to close to machine precision.
double norm_inv_cdf(double p);

std::vector<double> simulate_losses(const Portfolio& portfolio,
                                    std::size_t n_scenarios,
                                    std::uint64_t seed,
                                    unsigned n_threads = 0);

double irb_asymptotic_loss(double pd, double lgd, double rho, double confidence);

}  // namespace creditmc
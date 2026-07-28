import numpy as np
import time

start = time.time()

S = 100.0
upper_barrier = 120.0
r = 0.05
T = 1.0
K = 100.0
v0 = 0.04
α = 0.04
β = 1.5
σv = 0.3
ρ = -0.7
δ = 0.02
num_simulations = 10000
num_time_steps = 252

def heston_up_and_out_call_antithetic(S, upper_barrier, r, δ, T, K, v0, α, β, σv, ρ, num_simulations, num_time_steps):
    dt = T / num_time_steps
    half_N = num_simulations // 2

    payoffs_1 = np.zeros(half_N)
    payoffs_2 = np.zeros(half_N)

    for i in range(half_N):
        S1, v1 = S, v0
        S2, v2 = S, v0
        knocked_out_1 = False
        knocked_out_2 = False

        epsilon1 = np.random.normal(0, 1, num_time_steps)
        z2 = np.random.normal(0, 1, num_time_steps)
        epsilon2 = ρ * epsilon1 + np.sqrt(1 - ρ**2) * z2

        epsilon1_antithetic = -epsilon1
        epsilon2_antithetic = -epsilon2

        for t in range(num_time_steps):
            dS1 = (r - δ) * S1 * dt + np.sqrt(v1) * S1 * np.sqrt(dt) * epsilon1[t]
            dv1 = (α - β * v1) * dt + σv * np.sqrt(v1) * np.sqrt(dt) * epsilon2[t]
            S1 += dS1
            v1 = max(v1 + dv1, 0)
            if S1 >= upper_barrier:
                knocked_out_1 = True

            dS2 = (r - δ) * S2 * dt + np.sqrt(v2) * S2 * np.sqrt(dt) * epsilon1_antithetic[t]
            dv2 = (α - β * v2) * dt + σv * np.sqrt(v2) * np.sqrt(dt) * epsilon2_antithetic[t]
            S2 += dS2
            v2 = max(v2 + dv2, 0)
            if S2 >= upper_barrier:
                knocked_out_2 = True

        if not knocked_out_1:
            payoffs_1[i] = max(S1 - K, 0)
        if not knocked_out_2:
            payoffs_2[i] = max(S2 - K, 0)

    discounted_payoffs_1 = np.exp(-r * T) * payoffs_1
    discounted_payoffs_2 = np.exp(-r * T) * payoffs_2

    combined_payoffs = 0.5 * (discounted_payoffs_1 + discounted_payoffs_2)
    mean_price = np.mean(combined_payoffs)

    var_1 = np.var(discounted_payoffs_1, ddof=1)
    var_2 = np.var(discounted_payoffs_2, ddof=1)
    cov_12 = np.cov(discounted_payoffs_1, discounted_payoffs_2)[0, 1]

    combined_var = (var_1 + var_2 + 2 * cov_12) / 4
    std_error = np.sqrt(combined_var / half_N)

    conf_interval = 1.96 * std_error
    lower_bound = mean_price - conf_interval
    upper_bound = mean_price + conf_interval

    return mean_price, std_error, lower_bound, upper_bound

option_price, std_error, lower_bound, upper_bound = heston_up_and_out_call_antithetic(
    S, upper_barrier, r, δ, T, K, v0, α, β, σv, ρ, num_simulations, num_time_steps
)

print(f"The Simulated Value of the Up-and-Out Call Option: {option_price:.4f}")
print(f"The Standard Error of the Option: {std_error:.4f}")
print(f"95% Confidence Interval: [{lower_bound:.4f}, {upper_bound:.4f}]")

end = time.time()
print(f"Runtime of the program is {end - start}")

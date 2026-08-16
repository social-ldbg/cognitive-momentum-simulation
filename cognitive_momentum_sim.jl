using Random, Statistics, Plots, Plots.PlotMeasures, LaTeXStrings

const M = 1.0
const gamma = 0.2
const T = 0.08
const dt = 0.005
const t_max = 10.0
const n_steps = Int(t_max / dt)
const n_trials = 10000

F(mu) = 0.25 * mu^4 - 0.5 * mu^2 + 0.08 * mu
grad_F(mu) = mu^3 - mu + 0.08

const mu_local = -1.03783
const mu_barrier = 0.08052
const Delta_F = F(mu_barrier) - F(mu_local)
const Delta_mu = mu_barrier - mu_local

const K_max = 1.0
const p_max = sqrt(2 * M * K_max)

const p_crit_upper = gamma * Delta_mu + sqrt((gamma * Delta_mu)^2 + 2 * M * Delta_F)
const p_crit_lower = sqrt(2 * M * Delta_F)

function run_baoab_simulation(p0::Float64)
    c1 = exp(-(gamma / M) * dt)
    c2 = sqrt(M * T * (1.0 - c1^2))
    
    success_count = 0
    total_escape_time = 0.0

    for trial in 1:n_trials
        mu = mu_local
        p = p0
        escaped = false
        t_escape = t_max

        for step in 1:n_steps
            p -= 0.5 * dt * grad_F(mu)
            mu += 0.5 * dt * (p / M)
            p = c1 * p + c2 * randn()
            mu += 0.5 * dt * (p / M)
            p -= 0.5 * dt * grad_F(mu)

            if mu >= mu_barrier && !escaped
                escaped = true
                t_escape = step * dt
                break
            end
        end

        if escaped
            success_count += 1
            total_escape_time += t_escape
        else
            total_escape_time += t_max
        end
    end

    p_cross = success_count / n_trials
    mean_tau = total_escape_time / n_trials
    return p_cross, mean_tau
end

println("Running Monte Carlo simulations (10,000 trials x 40 steps)...")
p0_range = range(0.0, p_max, length=40)
p_cross_results = Float64[]
tau_results = Float64[]

for p0 in p0_range
    pc, tau = run_baoab_simulation(p0)
    push!(p_cross_results, pc)
    push!(tau_results, tau)
end

println("Generating PDF plot...")

default(fontfamily="sans-serif", titlefont=11, guidefont=10, tickfont=9, legendfont=8)

mu_grid = range(-1.8, 1.2, length=200)

p_A = plot(mu_grid, F.(mu_grid), label="F(" * L"\mu" * ")", lw=2, color=:blue,
           xlabel="Belief State " * L"\mu", 
           ylabel="Free Energy " * L"F(\mu)", 
           title="(A) Free Energy Landscape", legend=:topright)
scatter!(p_A, [mu_local], [F(mu_local)], color=:green, ms=5, label="Local Attractor")
scatter!(p_A, [mu_barrier], [F(mu_barrier)], color=:red, ms=5, label="Barrier Peak")

p_B = plot(p0_range, p_cross_results, label="P_cross (BAOAB)", lw=2, color=:purple,
           xlabel="Initial Momentum " * L"p_0", 
           ylabel="Penetration Probability", 
           title="(B) Phase Transition", legend=:topleft)
vline!(p_B, [p_crit_lower], linestyle=:dash, color=:orange, lw=1.5, label="p_crit (lower)")
vline!(p_B, [p_crit_upper], linestyle=:dash, color=:red, lw=1.5, label="p_crit (upper)")

p_C = plot(p0_range, tau_results, yscale=:log10, label="Mean Escape Time " * L"\tau", lw=2, color=:darkgreen,
           xlabel="Initial Momentum " * L"p_0", 
           ylabel="Escape Time " * L"\tau" * " (log scale)", 
           title="(C) Order Transition", legend=:bottomleft)
vline!(p_C, [p_crit_lower], linestyle=:dash, color=:orange, lw=1.5, label="p_crit (lower)")
vline!(p_C, [p_crit_upper], linestyle=:dash, color=:red, lw=1.5, label="p_crit (upper)")

fig = plot(p_A, p_B, p_C, layout=(3, 1), size=(800, 950), left_margin=14mm, bottom_margin=6mm, top_margin=4mm)
savefig(fig, "cognitive_momentum_simulation.pdf")
println("Successfully generated 'cognitive_momentum_simulation.pdf'!")
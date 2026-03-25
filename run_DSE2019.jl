"""
Julia version of DSE2019 lecture assignments script.
Ported from run_DSE2019.m by Fedor Iskhakov.
"""

include("src/DCEGM.jl")
using .DCEGM
using Printf, Plots

m = ModelDeaton()
println(m)

## Solve with VFI
if false
    @printf("\nSolving %s with value function iterations:\n", m.label)
    t = @elapsed solve_vfi!(m)
    @printf("Done in %s\n", ht(t))
    display(plot_policy(m))
end

## Solve with EGM
if false
    K = 1
    @printf("\nSolving %s with EGM %d times:\n", m.label, K)
    t = @elapsed begin
        for i in 1:K
            print(".")
            solve_egm!(m)
        end
    end
    @printf("\nDone in %s, on average %s per run\n", ht(t), ht(t / K))
end

## Simulate some data
if false
    solve_egm!(m)
    m.nsims = 100
    simulate!(m)
    println(m.sims)
    display(plot_sim(m, ["wealth0"]))
end

## Simulate flat consumption paths
if false
    m.df = 1 / (1 + m.r)
    m.sigma = 0.0
    m.init = [30.0, 35.0]
    m.nsims = 2
    solve_egm!(m)
    simulate!(m)
    display(plot_sim(m, ["consumption"]))
    solve_vfi!(m)
    simulate!(m)
    display(plot_sim(m, ["consumption"]))
end

## Flat consumption using retirement model without taste shocks
if false
    m2 = ModelRetirement(ngridm=500, sigma=0.0, nsims=2, init=[5.0, 20.0])
    m2.df = 1 / (1 + m2.r)
    m2.lambda = eps()
    t = @elapsed solve_dcegm!(m2)
    @printf("Retirement model solved with DC-EGM in %s\n", ht(t))
    display(plot_policy(m2))
    display(plot_value(m2))
    display(plot_prob_work(m2))
    savefig("figures/retirement_policy.pdf")
    savefig("figures/retirement_value.pdf")
    savefig("figures/retirement_prob_work.pdf")
    simulate!(m2)
    display(plot_sim(m2, ["consumption"]))
    savefig("figures/retirement_consumption.pdf")
end

## Retirement model with taste shocks
if false
    m2 = ModelRetirement(ngridm=500, sigma=0.35, nsims=100, init=[5.0, 20.0])
    m2.lambda = 0.2
    t = @elapsed solve_dcegm!(m2)
    @printf("Retirement model solved with DC-EGM in %s\n", ht(t))
    display(plot_prob_work(m2))
    savefig("figures/retirement_prob_work.pdf")
    simulate!(m2)
    display(plot_sim(m2, ["wealth1", "consumption", "retirement_age"]))
    savefig("figures/retirement_sim.pdf")
    println("Simulation plots for retirement model produced")
end

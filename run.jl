"""
Run script to demonstrate the models with consumption, savings, and DC-EGM.
Ported from run.m by Fedor Iskhakov.
"""

include("src/DCEGM.jl")
using .DCEGM
using Printf, Plots
using Statistics

## Flat simulated consumption path using Deaton model

m1 = ModelDeaton(label="Deaton model solved with VFI", sigma=0.0, init=[30.0, 35.0])
m1.df = 1 / (1 + m1.r)
@printf("Solving %s with value function iterations:\n", m1.label)
t = @elapsed solve_vfi!(m1)
@printf("VFI solver done in %s\n", ht(t))

m2 = ModelDeaton(label="Deaton model solved with EGM", sigma=0.0, init=[30.0, 35.0])
m2.df = 1 / (1 + m2.r)
nn = 100
@printf("Solving %s with EGM %d times: ", m2.label, nn)
t = @elapsed begin
    for i in 1:nn
        solve_egm!(m2)
    end
end
@printf("average run time is %s\n", ht(t / nn))

m1.nsims = 100
m2.nsims = 100
simulate!(m1)
simulate!(m2)

error1 = mean((maximum(m1.sims["consumption"], dims=1) .- minimum(m1.sims["consumption"], dims=1)) ./
              mean(m1.sims["consumption"], dims=1))
error2 = mean((maximum(m2.sims["consumption"], dims=1) .- minimum(m2.sims["consumption"], dims=1)) ./
              mean(m2.sims["consumption"], dims=1))

@printf("Average relative error in consumption (min-max/mean over lifecycle, averaged over individuals):\n")
@printf("VFI %1.15f\n", error1)
@printf("EGM %1.15f\n", error2)

display(plot_sim(m2, ["consumption"]))

m1.nsims = 2
m2.nsims = 2
simulate!(m1)
simulate!(m2)
display(plot_sim(m1, ["consumption"]))
display(plot_sim(m2, ["consumption"]))

println("\n--- Deaton model done ---\n")

## Nice simulation graphics using Phelps model
m3 = ModelPhelps(nsims=100)
solve_egm!(m3)
simulate!(m3)
display(plot_sim(m3))
println("Simulation plots for Phelps model produced")

println("\n--- Phelps model done ---\n")

## Flat simulated consumption path using Retirement model
m4 = ModelRetirement(ngridm=500, sigma=0.0, nsims=5, init=[5.0, 20.0])
m4.df = 1 / (1 + m4.r)
m4.lambda = eps()  # no EV taste shocks

t = @elapsed solve_dcegm!(m4)
@printf("Retirement model solved with DC-EGM in %s\n", ht(t))
display(plot_policy(m4))
savefig("figures/retirement_policy.pdf")
display(plot_value(m4))
savefig("figures/retirement_value.pdf")
display(plot_prob_work(m4))
savefig("figures/retirement_prob_work.pdf")
simulate!(m4)
display(plot_sim(m4, ["consumption"]))

println("\n--- Retirement model (no shocks) done ---\n")

## Nice simulation graphics using retirement model
m5 = ModelRetirement(ngridm=500, sigma=0.35, nsims=50, init=[5.0, 20.0])
m5.df = 1 / (1 + m5.r)
m5.lambda = 0.2  # some EV taste shocks

t = @elapsed solve_dcegm!(m5)
@printf("Retirement model solved with DC-EGM in %s\n", ht(t))
display(plot_policy(m5))
display(plot_value(m5))
display(plot_prob_work(m5))
simulate!(m5)
display(plot_sim(m5))
println("Simulation plots for retirement model produced")

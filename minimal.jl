"""
Minimal 13-line EGM implementation in Julia.
Ported from minimal.m by Fedor Iskhakov.
"""

using Plots
include("src/DCEGM.jl")
using .DCEGM

# Parameters
EXPN = 10          # Number of quadrature points
MMAX = 10.0        # Maximum wealth
NM = 100           # Number of grid points
TBAR = 25          # Number of time periods
SIGMA = 0.25       # Sigma parameter in logNormal distribution
Y = 1.0            # Wage income
R = 0.05           # Interest rate
DF = 0.95          # Discount factor

# 13 lines EGM implementation
quadp, quadw = quadpoints(EXPN, 0, 1)
quadstnorm = norminv.(quadp, 0, 1)
savingsgrid = collect(range(0, MMAX, length=NM))

policy = Vector{NamedTuple{(:w, :c), Tuple{Vector{Float64}, Vector{Float64}}}}(undef, TBAR)
policy[TBAR] = (w=[0.0, MMAX], c=[0.0, MMAX])

for it in TBAR-1:-1:1
    w1 = Y .+ exp.(quadstnorm .* SIGMA) .* (1 + R) .* savingsgrid'  # (expn × ngridm)
    c1 = linear_interp_extrap.(Ref(policy[it+1].w), Ref(policy[it+1].c), w1)
    rhs = quadw' * (1.0 ./ c1)
    c0 = 1.0 ./ (DF * (1 + R) .* vec(rhs))
    policy[it] = (w=vcat(0.0, savingsgrid .+ c0), c=vcat(0.0, c0))
end

# Plot the optimal policy functions
p = plot(xlabel="Wealth", ylabel="Optimal consumption",
         title="Optimal consumption rules by age",
         xlim=(0, MMAX), legend=false)
for it in TBAR:-1:1
    plot!(p, policy[it].w, policy[it].c)
end
savefig(p, "figures/minimal_policy.pdf")
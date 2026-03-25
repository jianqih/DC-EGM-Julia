"""
Deaton's consumption-savings model with income shocks and credit constraint.

Ported from MATLAB class by Fedor Iskhakov.
See Iskhakov, Jorgensen, Rust and Schjerning
"The Endogenous Grid Method for Discrete-Continuous Dynamic Choice Models
 with (or without) Taste Shocks" (QE, 2017)
"""

using Random, Printf, Plots

"""
    ModelDeaton

Deaton's consumption-savings model.
"""
mutable struct ModelDeaton
    # Parameters
    label::String
    Tbar::Int
    ngridm::Int
    mmax::Float64
    expn::Int
    nsims::Int
    r::Float64
    df::Float64
    sigma::Float64
    theta::Float64
    inc0::Float64
    inc1::Float64
    inc2::Float64
    init::Vector{Float64}
    # Solution
    policy::Vector{Polyline}
    value::Vector{Polyline}
    # Simulation results
    sims::Dict{String, Matrix{Float64}}
end

function ModelDeaton(;
    label = "Deaton's consumption model",
    Tbar = 25,
    ngridm = 100,
    mmax = 75.0,
    expn = 10,
    nsims = 10,
    r = 0.05,
    df = 0.95,
    sigma = 0.25,
    theta = 1.0,
    inc0 = 0.75,
    inc1 = 0.04,
    inc2 = 0.0004,
    init = [0.0, 30.0],
)
    ModelDeaton(label, Tbar, ngridm, mmax, expn, nsims, r, df, sigma, theta,
               inc0, inc1, inc2, collect(Float64, init),
               Polyline[], Polyline[], Dict{String, Matrix{Float64}}())
end

# Model functions
function util(m::ModelDeaton, c)
    if m.theta == 1.0
        return log.(c)
    else
        return (c .^ (1 - m.theta) .- 1) ./ (1 - m.theta)
    end
end

function mutil(m::ModelDeaton, c)
    if m.theta == 1.0
        return 1.0 ./ c
    else
        return c .^ (-m.theta)
    end
end

function imutil(m::ModelDeaton, mu)
    if m.theta == 1.0
        return 1.0 ./ mu
    else
        return mu .^ (-1.0 / m.theta)
    end
end

function income(m::ModelDeaton, it::Int, shock)
    age = it + 19
    return exp.(m.inc0 .+ m.inc1 * age .- m.inc2 * age^2 .+ shock)
end

function budget(m::ModelDeaton, it::Int, savings::AbstractVector, shocks::AbstractVector)
    # savings: 1×ngridm row → column, shocks: expn×1 column
    # output: (expn) × (ngridm) matrix
    w1 = savings' .* (1 + m.r) .+ income(m, it + 1, shocks)
    return w1
end

function mbudget(m::ModelDeaton, it::Int, savings::AbstractVector, shocks::AbstractVector)
    return fill(1.0 + m.r, length(shocks), length(savings))
end

# EGM Solver
function solve_egm!(m::ModelDeaton; compute_value::Bool=false)
    m.policy = Vector{Polyline}(undef, m.Tbar)
    m.value = Vector{Polyline}(undef, m.Tbar)
    
    quadp, quadw = quadpoints(m.expn, 0, 1)
    quadstnorm = norminv.(quadp, 0, 1)
    savingsgrid = collect(range(0, m.mmax, length=m.ngridm))
    
    for it in m.Tbar:-1:1
        if it == m.Tbar
            m.policy[it] = Polyline([0.0, m.mmax], [0.0, m.mmax], "Policy function in period T")
            if compute_value
                m.value[it] = Polyline([0.0, m.mmax], [0.0, NaN], "Value function in period T")
            else
                m.value[it] = Polyline()
            end
        else
            # Next period wealth matrix: (expn) × (ngridm)
            wk1 = budget(m, it, savingsgrid, quadstnorm .* m.sigma)
            # Next period consumption: interpolate policy(it+1) at wk1
            cons1 = interpolate_matrix(m.policy[it+1], wk1)
            # Marginal wealth
            mwk1 = mbudget(m, it, savingsgrid, quadstnorm .* m.sigma)
            # RHS of Euler equation
            rhs = quadw' * (mutil(m, cons1) .* mwk1)
            cons0 = imutil(m, m.df .* rhs)
            cons0 = vec(cons0)
            
            m.policy[it] = Polyline(savingsgrid .+ cons0, cons0, "Policy in period $it")
            m.policy[it] = inset(m.policy[it], 0.0, 0.0, 0) # credit constraint
            
            if compute_value
                ev = quadw' * value_function_matrix(m, it + 1, wk1)
                ev = vec(ev)
                m.value[it] = Polyline(savingsgrid .+ cons0, util(m, cons0) .+ m.df .* ev,
                                       "Value function in period $it")
                m.value[it] = inset(m.value[it], 0.0, ev[1], 0)
            else
                m.value[it] = Polyline()
            end
        end
    end
end

# VFI Solver
function solve_vfi!(m::ModelDeaton)
    m.policy = Vector{Polyline}(undef, m.Tbar)
    m.value = Vector{Polyline}(undef, m.Tbar)
    
    quadp, quadw = quadpoints(m.expn, 0, 1)
    quadstnorm = norminv.(quadp, 0, 1)
    wealthgrid = exp.(range(log(1e-4), log(m.mmax), length=m.ngridm))
    
    for it in m.Tbar:-1:1
        @printf("%2d ", it)
        if it == m.Tbar
            m.policy[it] = Polyline(collect(wealthgrid), collect(wealthgrid), "Policy function in period T")
            m.value[it] = Polyline(collect(wealthgrid), util(m, wealthgrid), "Value function in period T")
            println(repeat('.', m.ngridm))
        else
            px = Float64[]
            py = Float64[]
            vx = Float64[]
            vy = Float64[]
            x0 = wealthgrid[1] / 2.0
            
            for i in 1:m.ngridm
                if i > 1
                    x0 = py[end]  # last found optimum
                end
                
                function bellman(c)
                    if c < wealthgrid[i] && c > 0
                        wk1 = budget(m, it, [wealthgrid[i] - c], quadstnorm .* m.sigma)
                        ev = dot(quadw, [value_function(m, it + 1, wk1[k, 1]) for k in 1:m.expn])
                        return -(util(m, c) + m.df * ev)
                    else
                        return Inf
                    end
                end
                
                result = optimize(bellman, 1e-10, wealthgrid[i] - 1e-10, Brent())
                xo = Optim.minimizer(result)
                fo = Optim.minimum(result)
                
                push!(px, wealthgrid[i])
                push!(py, xo)
                push!(vx, wealthgrid[i])
                push!(vy, -fo)
                print(".")
            end
            println()
            
            m.policy[it] = Polyline(px, py, "Policy in period $it")
            m.value[it] = Polyline(vx, vy, "Value function in period $it")
        end
    end
end

# Value function with analytical part in credit constrained region
function value_function(m::ModelDeaton, it::Int, x::Real)
    p = m.value[it]
    if length(p) < 2
        error("Cannot compute value function at period $it: only $(length(p)) points")
    end
    if x < p.x[2] || it == m.Tbar
        return util(m, x) + m.df * p.y[1]
    else
        return linear_interp_extrap(p.x, p.y, x)
    end
end

function value_function_matrix(m::ModelDeaton, it::Int, X::AbstractMatrix)
    res = similar(X, Float64)
    for i in eachindex(X)
        res[i] = value_function(m, it, X[i])
    end
    return res
end

# Simulator
function simulate!(m::ModelDeaton; seed::Int=7134)
    if isempty(m.policy) || length(m.policy[1]) < 1
        error("The model should be solved first")
    end
    
    Random.seed!(seed)
    
    m.sims = Dict(
        "wealth0"     => fill(NaN, m.nsims, m.Tbar),
        "wealth1"     => fill(NaN, m.nsims, m.Tbar),
        "consumption" => fill(NaN, m.nsims, m.Tbar),
        "shock"       => fill(NaN, m.nsims, m.Tbar),
        "income"      => fill(NaN, m.nsims, m.Tbar),
    )
    
    for it in 1:m.Tbar
        if it == 1
            m.sims["wealth0"][:, it] = m.init[1] .+ rand(m.nsims) .* (m.init[2] - m.init[1])
        else
            shk = norminv.(rand(m.nsims), 0, 1) .* m.sigma
            m.sims["shock"][:, it] = shk
            m.sims["income"][:, it] = income(m, it, shk)
            for i in 1:m.nsims
                w1_vec = budget(m, it - 1, [m.sims["wealth1"][i, it-1]], [shk[i]])
                m.sims["wealth0"][i, it] = w1_vec[1, 1]
            end
        end
        # Consumption choice
        for i in 1:m.nsims
            m.sims["consumption"][i, it] = linear_interp_extrap(m.policy[it].x, m.policy[it].y,
                                                                 m.sims["wealth0"][i, it])
        end
        m.sims["wealth1"][:, it] = m.sims["wealth0"][:, it] .- m.sims["consumption"][:, it]
    end
end

# Plotting
function plot_policy(m::ModelDeaton)
    p = plot(title="$(m.label): optimal consumption rules",
             xlabel="Wealth", xlim=(0, m.mmax), grid=true, legend=false)
    for it in 1:m.Tbar
        plot!(p, m.policy[it].x, m.policy[it].y, linewidth=1)
    end
    return p
end

function plot_value(m::ModelDeaton)
    p = plot(title="$(m.label): value functions",
             xlabel="Wealth", xlim=(0, m.mmax), grid=true, legend=false)
    for it in 1:m.Tbar
        if length(m.value[it]) >= 2
            # Add analytical region
            k = 100
            pt = exp.(range(log(sqrt(eps())), log(m.value[it].x[2]), length=k))
            yy = [value_function(m, it, x) for x in pt]
            xx = vcat(pt, m.value[it].x[2:end])
            yval = vcat(yy, m.value[it].y[2:end])
            plot!(p, xx, yval, linewidth=1)
        end
    end
    return p
end

function plot_sim(m::ModelDeaton, fields::Vector{String}=String[])
    if isempty(fields)
        fields = collect(keys(m.sims))
    end
    plots = []
    for fld in fields
        if !haskey(m.sims, fld)
            continue
        end
        data = m.sims[fld]
        p = plot(title="$(m.label): simulated $fld",
                 xlabel="Age", xlim=(1, m.Tbar), legend=false)
        for i in 1:m.nsims
            plot!(p, 1:m.Tbar, data[i, :], color=:black, linewidth=0.5)
        end
        push!(plots, p)
    end
    return plots
end

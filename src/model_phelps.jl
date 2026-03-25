"""
Phelps model of consumption and savings with stochastic returns and credit constraint.

Ported from MATLAB class by Fedor Iskhakov.
See Iskhakov, Jorgensen, Rust and Schjerning
"The Endogenous Grid Method for Discrete-Continuous Dynamic Choice Models
 with (or without) Taste Shocks" (QE, 2017)
"""

using Random, Printf, Plots

"""
    ModelPhelps

Phelps's consumption-savings model with stochastic returns.
"""
mutable struct ModelPhelps
    label::String
    Tbar::Int
    ngridm::Int
    mmax::Float64
    expn::Int
    nsims::Int
    r::Float64
    df::Float64
    sigma::Float64
    init::Vector{Float64}
    # Solution
    policy::Vector{Polyline}
    value::Vector{Polyline}
    # Simulation results
    sims::Dict{String, Matrix{Float64}}
end

function ModelPhelps(;
    label = "Phelps's model",
    Tbar = 25,
    ngridm = 100,
    mmax = 75.0,
    expn = 10,
    nsims = 10,
    r = 0.05,
    df = 0.95,
    sigma = 0.05,
    init = [0.0, 30.0],
)
    ModelPhelps(label, Tbar, ngridm, mmax, expn, nsims, r, df, sigma,
               collect(Float64, init),
               Polyline[], Polyline[], Dict{String, Matrix{Float64}}())
end

# Model functions (log utility)
util(::ModelPhelps, c) = log.(c)
mutil(::ModelPhelps, c) = 1.0 ./ c
imutil(::ModelPhelps, mu) = 1.0 ./ mu

function budget(m::ModelPhelps, it::Int, savings::AbstractVector, shocks::AbstractVector)
    # w1 = savings * exp(r + shock - σ²/2) + tiny number to avoid NaN
    return savings' .* exp.(m.r .+ shocks .- m.sigma^2 / 2) .+ 1e-8
end

function mbudget(m::ModelPhelps, it::Int, savings::AbstractVector, shocks::AbstractVector)
    return exp.(m.r .+ shocks .- m.sigma^2 / 2) * ones(1, length(savings))
end

# EGM Solver
function solve_egm!(m::ModelPhelps; compute_value::Bool=false)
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
            wk1 = budget(m, it, savingsgrid, quadstnorm .* m.sigma)
            cons1 = interpolate_matrix(m.policy[it+1], wk1)
            mwk1 = mbudget(m, it, savingsgrid, quadstnorm .* m.sigma)
            rhs = quadw' * (mutil(m, cons1) .* mwk1)
            cons0 = imutil(m, m.df .* rhs)
            cons0 = vec(cons0)
            
            m.policy[it] = Polyline(savingsgrid .+ cons0, cons0, "Policy in period $it")
            m.policy[it] = inset(m.policy[it], 0.0, 0.0, 0)
            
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

# Value function with analytical part 
function value_function(m::ModelPhelps, it::Int, x::Real)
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

function value_function_matrix(m::ModelPhelps, it::Int, X::AbstractMatrix)
    res = similar(X, Float64)
    for i in eachindex(X)
        res[i] = value_function(m, it, X[i])
    end
    return res
end

# VFI Solver
function solve_vfi!(m::ModelPhelps)
    m.policy = Vector{Polyline}(undef, m.Tbar)
    m.value = Vector{Polyline}(undef, m.Tbar)
    
    quadp, quadw = quadpoints(m.expn, 0, 1)
    quadstnorm = norminv.(quadp, 0, 1)
    wealthgrid = exp.(range(log(1e-4), log(m.mmax), length=m.ngridm))
    
    for it in m.Tbar:-1:1
        @printf("%2d ", it)
        if it == m.Tbar
            m.policy[it] = Polyline(collect(wealthgrid), collect(wealthgrid), "Policy in period T")
            m.value[it] = Polyline(collect(wealthgrid), util(m, wealthgrid), "Value in period T")
            println(repeat('.', m.ngridm))
        else
            px, py, vx, vy = Float64[], Float64[], Float64[], Float64[]
            x0 = wealthgrid[1] / 2.0
            
            for i in 1:m.ngridm
                if i > 1; x0 = py[end]; end
                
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
                push!(px, wealthgrid[i]); push!(py, Optim.minimizer(result))
                push!(vx, wealthgrid[i]); push!(vy, -Optim.minimum(result))
                print(".")
            end
            println()
            m.policy[it] = Polyline(px, py, "Policy in period $it")
            m.value[it] = Polyline(vx, vy, "Value in period $it")
        end
    end
end

# Simulator
function simulate!(m::ModelPhelps; seed::Int=7134)
    if isempty(m.policy) || length(m.policy[1]) < 1
        error("The model should be solved first")
    end
    
    Random.seed!(seed)
    
    m.sims = Dict(
        "wealth0"     => fill(NaN, m.nsims, m.Tbar),
        "wealth1"     => fill(NaN, m.nsims, m.Tbar),
        "consumption" => fill(NaN, m.nsims, m.Tbar),
        "shock"       => fill(NaN, m.nsims, m.Tbar),
        "return"      => fill(NaN, m.nsims, m.Tbar),
    )
    
    for it in 1:m.Tbar
        if it == 1
            m.sims["wealth0"][:, it] = m.init[1] .+ rand(m.nsims) .* (m.init[2] - m.init[1])
        else
            shk = norminv.(rand(m.nsims), 0, 1) .* m.sigma
            m.sims["shock"][:, it] = shk
            m.sims["return"][:, it] = exp.(m.r .+ shk .- m.sigma^2 / 2)
            for i in 1:m.nsims
                w1_vec = budget(m, it - 1, [m.sims["wealth1"][i, it-1]], [shk[i]])
                m.sims["wealth0"][i, it] = w1_vec[1, 1]
            end
        end
        for i in 1:m.nsims
            m.sims["consumption"][i, it] = linear_interp_extrap(m.policy[it].x, m.policy[it].y,
                                                                 m.sims["wealth0"][i, it])
        end
        m.sims["wealth1"][:, it] = m.sims["wealth0"][:, it] .- m.sims["consumption"][:, it]
    end
end

# Plotting
function plot_policy(m::ModelPhelps)
    p = plot(title="$(m.label): optimal consumption rules",
             xlabel="Wealth", xlim=(0, m.mmax), grid=true, legend=false)
    for it in 1:m.Tbar
        plot!(p, m.policy[it].x, m.policy[it].y, linewidth=1)
    end
    return p
end

function plot_sim(m::ModelPhelps, fields::Vector{String}=String[])
    if isempty(fields)
        fields = collect(keys(m.sims))
    end
    plots = []
    for fld in fields
        if !haskey(m.sims, fld); continue; end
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

"""
Retirement model with consumption, savings, income shocks, credit constraint,
and discrete retirement choice.

Ported from MATLAB class by Fedor Iskhakov, Australian National University, 2016.
See Iskhakov, Jorgensen, Rust and Schjerning
"The Endogenous Grid Method for Discrete-Continuous Dynamic Choice Models
 with (or without) Taste Shocks" (QE, 2017)
"""

using Random, Printf, Plots

"""
    ModelRetirement

Consumption-savings model with retirement choice, solved via DC-EGM.
`working=1` for worker, `working=2` for retiree.
"""
mutable struct ModelRetirement
    label::String
    Tbar::Int
    ngridm::Int
    mmax::Float64
    expn::Int
    nsims::Int
    init::Vector{Float64}
    r::Float64
    df::Float64
    sigma::Float64
    duw::Float64
    theta::Float64
    inc0::Float64
    inc1::Float64
    inc2::Float64
    cfloor::Float64
    lambda::Float64
    # Solution: policy[id, it] and value[id, it] where id=1 worker, id=2 retiree
    policy::Matrix{Polyline}
    value::Matrix{Polyline}
    # Simulation results
    sims::Dict{String, Union{Matrix{Float64}, Vector{Float64}}}
end

function ModelRetirement(;
    label = "Consumption model with retirement",
    Tbar = 25,
    ngridm = 500,
    mmax = 50.0,
    expn = 5,
    nsims = 10,
    init = [10.0, 30.0],
    r = 0.05,
    df = 0.95,
    sigma = 0.25,
    duw = 0.35,
    theta = 1.95,
    inc0 = 0.75,
    inc1 = 0.04,
    inc2 = 0.0002,
    cfloor = 0.001,
    lambda = 0.02,
)
    ModelRetirement(label, Tbar, ngridm, mmax, expn, nsims, collect(Float64, init),
                    r, df, sigma, duw, theta, inc0, inc1, inc2, cfloor, lambda,
                    Matrix{Polyline}(undef, 0, 0), Matrix{Polyline}(undef, 0, 0),
                    Dict{String, Union{Matrix{Float64}, Vector{Float64}}}())
end

# Model functions
function util(m::ModelRetirement, c, working::Int)
    if m.theta == 1.0
        u = log.(c)
    else
        u = (c .^ (1 - m.theta) .- 1) ./ (1 - m.theta)
    end
    return u .- m.duw * (working == 1)
end

function mutil(m::ModelRetirement, c)
    if m.theta == 1.0
        return 1.0 ./ c
    else
        return c .^ (-m.theta)
    end
end

function imutil(m::ModelRetirement, mu)
    if m.theta == 1.0
        return 1.0 ./ mu
    else
        return mu .^ (-1.0 / m.theta)
    end
end

function income(m::ModelRetirement, it::Int, shock)
    age = it + 19
    return exp.(m.inc0 .+ m.inc1 * age .- m.inc2 * age^2 .+ shock)
end

function budget(m::ModelRetirement, it::Int, savings::AbstractVector, shocks::AbstractVector, working::Int)
    w1 = savings' .* (1 + m.r) .+ (working == 1) .* income(m, it + 1, shocks)
    return w1
end

function mbudget(m::ModelRetirement, it::Int, savings::AbstractVector, shocks::AbstractVector, working::Int)
    return fill(1.0 + m.r, length(shocks), length(savings))
end

# Logsum and choice probability (EV taste shocks)
function logsum(m::ModelRetirement, x::AbstractMatrix)
    # x has rows = choices, columns = states; logsum by columns
    mx = maximum(x, dims=1)
    mxx = x .- mx
    return vec(mx .+ m.lambda .* log.(sum(exp.(mxx ./ m.lambda), dims=1)))
end

function chpr(m::ModelRetirement, x::AbstractMatrix)
    # Choice probability of the first row
    mx = maximum(x, dims=1)
    mxx = x .- mx
    return vec(exp.(mxx[1:1, :] ./ m.lambda) ./ sum(exp.(mxx ./ m.lambda), dims=1))
end

# Value function with analytical credit-constrained region
function value_function(m::ModelRetirement, working::Int, it::Int, x::Real)
    p = m.value[working, it]
    if length(p) < 2
        error("Cannot compute value at period $it, working=$working: only $(length(p)) points")
    end
    if x < p.x[2] || it == m.Tbar
        return util(m, x, working) + m.df * p.y[1]
    else
        return linear_interp_extrap(p.x, p.y, x)
    end
end

function value_function_vec(m::ModelRetirement, working::Int, it::Int, xvec::AbstractVector)
    return [value_function(m, working, it, x) for x in xvec]
end

function value_function_matrix(m::ModelRetirement, working::Int, it::Int, X::AbstractMatrix)
    res = similar(X, Float64)
    for i in eachindex(X)
        res[i] = value_function(m, working, it, X[i])
    end
    return res
end

# DC-EGM Solver
function solve_dcegm!(m::ModelRetirement)
    if m.lambda < eps() && m.sigma > eps()
        error("Solution with income shocks but without taste shocks not supported!\n" *
              "Set lambda > 0 or sigma = 0")
    end
    
    m.policy = Matrix{Polyline}(undef, 2, m.Tbar)
    m.value = Matrix{Polyline}(undef, 2, m.Tbar)
    
    quadp, quadw = quadpoints(m.expn, 0, 1)
    quadstnorm = norminv.(quadp, 0, 1)
    savingsgrid = collect(range(0, m.mmax, length=m.ngridm))
    
    print("t:")
    for it in m.Tbar:-1:1
        print(" $it")
        if it == m.Tbar
            for id in 1:2
                m.policy[id, it] = Polyline([0.0, m.mmax], [0.0, m.mmax], "Policy in period T")
                m.value[id, it] = Polyline([0.0, m.mmax], [0.0, NaN], "Value in period T")
            end
        else
            for id in 1:2  # 1=worker, 2=retiree
                wk1 = budget(m, it, savingsgrid, quadstnorm .* m.sigma, id)
                wk1 = max.(m.cfloor, wk1)
                
                # Next period values for both choices (reshaped to vectors)
                wk1_flat = vec(wk1)
                vl1_work = value_function_vec(m, 1, it + 1, wk1_flat)
                vl1_ret  = value_function_vec(m, 2, it + 1, wk1_flat)
                vl1 = hcat(vl1_work, vl1_ret)'  # 2 × length matrix
                
                # Probability to remain working (only if currently working)
                pr1 = (id == 1) .* chpr(m, vl1)
                
                # Next period consumption for both choices
                cons1_work = interpolate_matrix(m.policy[1, it+1], wk1)
                cons1_ret  = interpolate_matrix(m.policy[2, it+1], wk1)
                
                # Marginal utility weighted by choice probabilities
                pr1_mat = reshape(pr1, size(wk1))
                mu1 = pr1_mat .* mutil(m, cons1_work) .+ (1.0 .- pr1_mat) .* mutil(m, cons1_ret)
                
                mwk1 = mbudget(m, it, savingsgrid, quadstnorm .* m.sigma, id)
                rhs = quadw' * (mu1 .* mwk1)
                cons0 = vec(imutil(m, m.df .* rhs))
                
                m.policy[id, it] = Polyline(savingsgrid .+ cons0, cons0,
                                            "period $it, choice $id (1=working)")
                
                # Value function
                if id == 1
                    # Worker: logsum over choices
                    ev = quadw' * reshape(logsum(m, vl1), size(wk1))
                else
                    # Retiree: just retiree value
                    ev = quadw' * value_function_matrix(m, 2, it + 1, wk1)
                end
                ev = vec(ev)
                
                m.value[id, it] = Polyline(savingsgrid .+ cons0,
                                           util(m, cons0, id) .+ m.df .* ev,
                                           "VF in period $it, choice $id (1=working)")
                
                # Secondary envelope (only for workers)
                if id == 1
                    minx = minimum(m.value[id, it].x)
                    if m.value[id, it].x[1] <= minx
                        cleaned, indxdel, newdots = secondary_envelope(m.value[id, it])
                        m.value[id, it] = cleaned
                    else
                        # Special case: bend-back goes below first point
                        x1 = collect(range(minx, m.value[id, it].x[1], length=max(2, div(m.ngridm, 10))))
                        x1 = x1[1:end-1]  # skip last to avoid repeat
                        y1 = util(m, x1, id) .+ m.df * ev[1]
                        m.value[id, it] = inset(m.value[id, it], x1, y1, 0)
                        m.policy[id, it] = inset(m.policy[id, it], x1, x1, 0)
                        cleaned, indxdel, newdots = secondary_envelope(m.value[id, it])
                        m.value[id, it] = cleaned
                    end
                    m.value[id, it].label = "VF in period $it, choice $id (1=working), cleaned"
                    
                    if !isempty(indxdel)
                        # Adjust policy function after secondary envelope
                        newpolicy = zeros(length(newdots), 3)
                        for i in 1:length(newdots)
                            newpolicy[i, 1] = newdots.x[i]
                            # Interpolate from left
                            jj_left = findall(m.policy[id, it].x .< newdots.x[i])
                            jj_left = setdiff(jj_left, indxdel)
                            if !isempty(jj_left)
                                j_left = maximum(jj_left)
                                newpolicy[i, 2] = linear_interp_extrap(
                                    m.policy[id, it].x[j_left:j_left+1],
                                    m.policy[id, it].y[j_left:j_left+1],
                                    newdots.x[i])
                            end
                            # Interpolate from right
                            jj_right = findall(m.policy[id, it].x .> newdots.x[i])
                            jj_right = setdiff(jj_right, indxdel)
                            if !isempty(jj_right)
                                j_right = minimum(jj_right)
                                newpolicy[i, 3] = linear_interp_extrap(
                                    m.policy[id, it].x[j_right-1:j_right],
                                    m.policy[id, it].y[j_right-1:j_right],
                                    newdots.x[i])
                            end
                        end
                        
                        # Remove inferior points
                        m.policy[id, it] = thinout(m.policy[id, it], indxdel)
                        
                        # Add new points (discontinuities)
                        for i in 1:size(newpolicy, 1)
                            j_ins = findfirst(m.policy[id, it].x .> newpolicy[i, 1])
                            if !isnothing(j_ins)
                                m.policy[id, it] = inset(m.policy[id, it],
                                    newpolicy[i, 1] - 1e3 * eps(), newpolicy[i, 2], j_ins - 1)
                                m.policy[id, it] = inset(m.policy[id, it],
                                    newpolicy[i, 1], newpolicy[i, 3], j_ins)
                            end
                        end
                    end
                end
                
                # Add credit constraint point
                m.policy[id, it] = inset(m.policy[id, it], 0.0, 0.0, 0)
                m.value[id, it] = inset(m.value[id, it], 0.0, ev[1], 0)
            end
        end
    end
    println()
end

# Simulator
function simulate!(m::ModelRetirement; seed::Int=7134)
    if size(m.policy, 1) == 0 || length(m.policy[1, 1]) < 1
        error("The model should be solved first")
    end
    
    Random.seed!(seed)
    
    m.sims = Dict{String, Union{Matrix{Float64}, Vector{Float64}}}(
        "wealth0"        => fill(NaN, m.nsims, m.Tbar),
        "wealth1"        => fill(NaN, m.nsims, m.Tbar),
        "consumption"    => fill(NaN, m.nsims, m.Tbar),
        "shock"          => fill(NaN, m.nsims, m.Tbar),
        "income"         => fill(NaN, m.nsims, m.Tbar),
        "worker"         => fill(NaN, m.nsims, m.Tbar),
        "prob_work"      => fill(NaN, m.nsims, m.Tbar),
        "retirement_age" => fill(NaN, m.nsims),
    )
    
    for it in 1:m.Tbar
        if it == 1
            m.sims["wealth0"][:, it] = m.init[1] .+ rand(m.nsims) .* (m.init[2] - m.init[1])
            m.sims["worker"][:, it] .= 1.0  # everyone starts as worker
        else
            working = m.sims["prob_work"][:, it-1] .> rand(m.nsims)
            
            # Update working status
            for i in 1:m.nsims
                if working[i]
                    m.sims["worker"][i, it] = 1.0
                else
                    m.sims["worker"][i, it] = 2.0
                end
            end
            
            # Record retirement age
            for i in 1:m.nsims
                if m.sims["worker"][i, it-1] == 1.0 && m.sims["worker"][i, it] == 2.0
                    m.sims["retirement_age"][i] = Float64(it)
                end
            end
            
            # Simulate shocks for workers
            work_idx = findall(working)
            shk = norminv.(rand(length(work_idx)), 0, 1) .* m.sigma
            m.sims["shock"][work_idx, it] = shk
            
            # Compute wealth: first as retired, then correct for workers
            for i in 1:m.nsims
                w1_ret = budget(m, it - 1, [m.sims["wealth1"][i, it-1]], [0.0], 2)
                m.sims["wealth0"][i, it] = w1_ret[1, 1]
            end
            for (idx, i) in enumerate(work_idx)
                w1_work = budget(m, it - 1, [m.sims["wealth1"][i, it-1]], [shk[idx]], 1)
                m.sims["wealth0"][i, it] = w1_work[1, 1]
            end
            m.sims["income"][:, it] .= 0.0
            for (idx, i) in enumerate(work_idx)
                m.sims["income"][i, it] = income(m, it, shk[idx])
            end
        end
        
        # Choice probability to remain worker
        for i in 1:m.nsims
            v_work = value_function(m, 1, it, m.sims["wealth0"][i, it])
            v_ret  = value_function(m, 2, it, m.sims["wealth0"][i, it])
            vl = [v_work; v_ret]
            pr = chpr(m, reshape(vl, 2, 1))
            m.sims["prob_work"][i, it] = (m.sims["worker"][i, it] == 1.0) * pr[1]
        end
        
        # Consumption choice
        for i in 1:m.nsims
            if m.sims["prob_work"][i, it] > rand()
                # Working
                m.sims["consumption"][i, it] = linear_interp_extrap(
                    m.policy[1, it].x, m.policy[1, it].y, m.sims["wealth0"][i, it])
            else
                # Retired
                m.sims["consumption"][i, it] = linear_interp_extrap(
                    m.policy[2, it].x, m.policy[2, it].y, m.sims["wealth0"][i, it])
            end
        end
        
        m.sims["wealth1"][:, it] = m.sims["wealth0"][:, it] .- m.sims["consumption"][:, it]
    end
end

# Plotting
function plot_policy(m::ModelRetirement)
    p1 = plot(title="Worker", xlabel="Wealth", xlim=(0, m.mmax), grid=true, legend=false)
    p2 = plot(title="Retiree", xlabel="Wealth", xlim=(0, m.mmax), grid=true, legend=false)
    for it in 1:m.Tbar
        plot!(p1, m.policy[1, it].x, m.policy[1, it].y, linewidth=1)
        plot!(p2, m.policy[2, it].x, m.policy[2, it].y, linewidth=1)
    end
    return plot(p1, p2, layout=(1, 2),
                plot_title="$(m.label): optimal consumption rules")
end

function plot_value(m::ModelRetirement)
    p1 = plot(title="Worker", xlabel="Wealth", xlim=(0, m.mmax), grid=true, legend=false)
    p2 = plot(title="Retiree", xlabel="Wealth", xlim=(0, m.mmax), grid=true, legend=false)
    k = 100
    for it in 1:m.Tbar
        for id in 1:2
            if length(m.value[id, it]) >= 2
                pt = exp.(range(log(0.01), log(m.value[id, it].x[2]), length=k))
                yy = [value_function(m, id, it, x) for x in pt]
                xx = vcat(pt, m.value[id, it].x[2:end])
                yval = vcat(yy, m.value[id, it].y[2:end])
                if id == 1
                    plot!(p1, xx, yval, linewidth=1)
                else
                    plot!(p2, xx, yval, linewidth=1)
                end
            end
        end
    end
    return plot(p1, p2, layout=(1, 2),
                plot_title="$(m.label): value functions")
end

function plot_prob_work(m::ModelRetirement)
    k = 100
    p = plot(title="$(m.label): Probability to remain working by age",
             xlabel="Wealth", ylabel="Probability", xlim=(0, m.mmax), ylim=(0, 1),
             grid=true, legend=false)
    for it in 1:m.Tbar
        if length(m.value[1, it]) >= 2 && length(m.value[2, it]) >= 2
            # Use worker value grid, interpolate retiree
            xx = m.value[1, it].x[2:end]
            # Add analytical region
            pt = exp.(range(log(0.01), log(m.value[1, it].x[2]), length=k))
            xx = vcat(pt, xx)
            v_work = [value_function(m, 1, it, x) for x in xx]
            v_ret = [value_function(m, 2, it, x) for x in xx]
            vl = hcat(v_work, v_ret)'
            yy = chpr(m, vl)
            plot!(p, xx, yy, linewidth=1)
        end
    end
    return p
end

function plot_sim(m::ModelRetirement, fields::Vector{String}=String[])
    if isempty(fields)
        fields = ["wealth0", "wealth1", "consumption", "income", "worker", "prob_work"]
    end
    plots = []
    for fld in fields
        if !haskey(m.sims, fld); continue; end
        data = m.sims[fld]
        if isa(data, Vector)
            # Histogram (e.g., retirement_age)
            p = histogram(filter(!isnan, data),
                          title="$(m.label): retirement age distribution",
                          legend=false)
            push!(plots, p)
        else
            p = plot(title="$(m.label): simulated $fld",
                     xlabel="Age", xlim=(1, m.Tbar), legend=false)
            for i in 1:m.nsims
                plot!(p, 1:m.Tbar, data[i, :], color=:black, linewidth=0.5)
            end
            # Add retirement markers
            ret_ages = m.sims["retirement_age"]
            for i in 1:m.nsims
                if !isnan(ret_ages[i])
                    ra = Int(ret_ages[i]) - 1
                    if ra >= 1 && ra <= m.Tbar
                        scatter!(p, [ra], [data[i, ra]], color=:black,
                                 markersize=3, markershape=:square)
                    end
                end
            end
            push!(plots, p)
        end
    end
    return plots
end

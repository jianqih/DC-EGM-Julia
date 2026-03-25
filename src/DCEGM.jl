"""
    DCEGM

Julia implementation of the DC-EGM algorithm for solving discrete-continuous
dynamic choice models. Ported from MATLAB code by Fedor Iskhakov.

Includes:
- `ModelDeaton`: Deaton's consumption-savings model
- `ModelPhelps`: Phelps's model with stochastic returns
- `ModelRetirement`: Retirement choice model solved with DC-EGM

See Iskhakov, Jorgensen, Rust and Schjerning (QE, 2017).
"""
module DCEGM

using Printf
using Optim
using Roots
using Distributions
using Random
using Plots
using LinearAlgebra

include("utils.jl")
include("polyline.jl")
include("model_deaton.jl")
include("model_phelps.jl")
include("model_retirement.jl")

export Polyline, interpolate, interpolate_matrix, inset, thinout, grow, chop,
       upper_envelope, secondary_envelope, polydiff,
       linear_interp_extrap,
       quadpoints, norminv, ht,
       ModelDeaton, ModelPhelps, ModelRetirement,
       solve_egm!, solve_vfi!, solve_dcegm!, simulate!,
       plot_policy, plot_value, plot_sim, plot_prob_work,
       util, mutil, imutil, income, budget, mbudget,
       value_function, logsum, chpr

end # module

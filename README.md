# DC-EGM in Julia

Julia implementation of the EGM and DC-EGM algorithms for solving dynamic stochastic lifecycle models of consumption and savings, with additional discrete choices. Ported from the [MATLAB implementation](https://github.com/fediskhakov/dcegm) by Fedor Iskhakov.

## Models

Three models are solved using these methods:

| Model | Method | Description |
|-------|--------|-------------|
| **Deaton** | EGM | Consumption and savings with idiosyncratic wage shocks and credit constraints |
| **Phelps** | EGM | Consumption and savings with stochastic returns and credit constraints |
| **Retirement** | DC-EGM | Consumption, savings and retirement decisions with wage shocks, credit constraints and absorbing retirement |

The code also contains:
- `Polyline` — a struct and toolset for working with linearly interpolated functions, including the upper envelope algorithm
- A minimal ~13-line EGM implementation in [`minimal.jl`](minimal.jl)

## Project Structure

```
├── Project.toml              # Julia package dependencies
├── minimal.jl                # Minimal EGM implementation
├── run.jl                    # Main demo script
├── run_DSE2019.jl            # DSE2019 lecture assignments script
└── src/
    ├── DCEGM.jl              # Module definition and exports
    ├── utils.jl              # quadpoints, norminv, ht
    ├── polyline.jl           # Polyline struct and algorithms
    ├── model_deaton.jl       # Deaton model (EGM, VFI)
    ├── model_phelps.jl       # Phelps model (EGM)
    └── model_retirement.jl   # Retirement model (DC-EGM)
```

## Installation

1. Clone or download this repository.
2. Open a Julia REPL and install dependencies:

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

### Dependencies

- [Distributions.jl](https://github.com/JuliaStats/Distributions.jl) — normal quantile function
- [Optim.jl](https://github.com/JuliaNLSolvers/Optim.jl) — VFI solver (Brent's method)
- [Roots.jl](https://github.com/JuliaMath/Roots.jl) — root-finding for upper envelope intersections
- [Plots.jl](https://github.com/JuliaPlots/Plots.jl) — visualization

## Quick Start

```julia
include("src/DCEGM.jl")
using .DCEGM

# Solve and simulate Deaton's model
m = ModelDeaton()
solve_egm!(m)
simulate!(m)
display(plot_policy(m))
display(plot_sim(m, ["consumption"]))

# Solve and simulate the retirement model
m2 = ModelRetirement(ngridm=500, sigma=0.35, lambda=0.2, nsims=50)
solve_dcegm!(m2)
simulate!(m2)
display(plot_policy(m2))
display(plot_value(m2))
display(plot_prob_work(m2))
display(plot_sim(m2))
```

Or run the full demo:

```julia
include("run.jl")
```

## Minimal EGM (13 lines)

The core of the EGM algorithm for a consumption-savings lifecycle model with credit constraints:

```julia
quadp, quadw = quadpoints(EXPN, 0, 1)
quadstnorm = norminv.(quadp, 0, 1)
savingsgrid = collect(range(0, MMAX, length=NM))

policy = Vector{NamedTuple{(:w,:c), Tuple{Vector{Float64},Vector{Float64}}}}(undef, TBAR)
policy[TBAR] = (w=[0.0, MMAX], c=[0.0, MMAX])

for it in TBAR-1:-1:1
    w1 = Y .+ exp.(quadstnorm .* SIGMA) .* (1+R) .* savingsgrid'
    c1 = linear_interp_extrap.(Ref(policy[it+1].w), Ref(policy[it+1].c), w1)
    rhs = quadw' * (1.0 ./ c1)
    c0 = 1.0 ./ (DF * (1+R) .* vec(rhs))
    policy[it] = (w=vcat(0.0, savingsgrid .+ c0), c=vcat(0.0, c0))
end
```

## API Reference

### Model Types

- `ModelDeaton(; Tbar, ngridm, mmax, r, df, sigma, theta, ...)` — Deaton model
- `ModelPhelps(; Tbar, ngridm, mmax, r, df, sigma, ...)` — Phelps model
- `ModelRetirement(; Tbar, ngridm, mmax, r, df, sigma, theta, duw, lambda, ...)` — Retirement model

### Solvers

| Function | Models | Description |
|----------|--------|-------------|
| `solve_egm!(m)` | Deaton, Phelps | Endogenous grid method |
| `solve_vfi!(m)` | Deaton, Phelps | Value function iteration |
| `solve_dcegm!(m)` | Retirement | DC-EGM with secondary envelope |

### Simulation

- `simulate!(m; seed=7134)` — simulate lifecycle paths from the solved model

### Plotting

| Function | Description |
|----------|-------------|
| `plot_policy(m)` | Optimal consumption rules by age |
| `plot_value(m)` | Value functions by age |
| `plot_sim(m, fields)` | Simulated lifecycle paths |
| `plot_prob_work(m)` | Probability of remaining a worker (retirement model only) |

### Polyline Tools

- `Polyline(x, y, label)` — piecewise-linear function
- `interpolate(p, xq)` — linear interpolation with extrapolation
- `upper_envelope(ps)` — upper envelope over an array of polylines
- `secondary_envelope(p)` — clean up non-convex regions (loop-backs)
- `inset`, `thinout`, `grow`, `chop`, `polydiff` — grid manipulation

## References

1. Christopher D. Carroll, "[The method of endogenous gridpoints for solving dynamic stochastic optimization problems](http://www.sciencedirect.com/science/article/pii/S0165176505003368)" (*Economics Letters*, 2006)
2. Iskhakov, Jorgensen, Rust and Schjerning, "[The Endogenous Grid Method for Discrete-Continuous Dynamic Choice Models with (or without) Taste Shocks](http://onlinelibrary.wiley.com/doi/10.3982/QE643/full)" (*Quantitative Economics*, 2017)

## License

See [LICENSE](dcegm/LICENSE).

"""
Utility functions for DCEGM.
Ported from MATLAB code by Fedor Iskhakov.
"""

using Distributions: Normal, quantile

"""
    quadpoints(n, lbnd, ubnd)

Return `n` Gauss-Legendre quadrature abscissae and weights over the interval `[lbnd, ubnd]`.
Adapted from Numerical Recipes.
"""
function quadpoints(n::Int, lbnd::Real, ubnd::Real)
    x = zeros(n)
    w = zeros(n)
    EPS = 3.0e-14
    m = div(n + 1, 2)
    xm = (ubnd + lbnd) / 2.0
    xl = (ubnd - lbnd) / 2.0
    for i in 1:m
        z = cos(π * (i - 0.25) / (n + 0.5))
        z1 = 1.0e99
        pp = 0.0
        while abs(z - z1) > EPS
            p1 = 1.0
            p2 = 0.0
            for j in 1:n
                p3 = p2
                p2 = p1
                p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j
            end
            pp = n * (z * p1 - p2) / (z^2 - 1.0)
            z1 = z
            z = z1 - p1 / pp
        end
        x[i]       = xm - xl * z
        x[n+1-i]   = xm + xl * z
        w[i]       = 2.0 * xl / ((1.0 - z^2) * pp^2)
        w[n+1-i]   = w[i]
    end
    return x, w
end

"""
    norminv(x, μ=0, σ=1)

Quantile function of the normal distribution with mean `μ` and standard deviation `σ`.
"""
norminv(x, μ=0.0, σ=1.0) = quantile(Normal(μ, σ), x)

"""
    ht(x)

Display time `x` (in seconds) in human-readable form.
"""
function ht(x::Real)
    names = ["s", "m", "h", " day", " week", " year"]
    plural = ["", "", "", "s", "s", "s"]
    dividers = [1, 60, 3600, 86400, 604800, 31449600]

    str = ""
    for i in length(names):-1:1
        if dividers[i] > 1
            dig = floor(x / dividers[i])
            digstr = @sprintf("%1.0f", dig)
        else
            dig = x
            digstr = @sprintf("%1.3f", dig)
        end
        if dig > 1
            str *= " $(digstr)$(names[i])$(plural[i])"
        elseif dig > 0
            str *= " $(digstr)$(names[i])"
        end
        x -= dig * dividers[i]
    end
    return strip(str)
end

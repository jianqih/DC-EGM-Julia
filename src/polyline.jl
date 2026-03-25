"""
Polyline type: a function linearly interpolated on a grid.
Implements tools for working with arrays of these lines including
upper envelope and secondary envelope computations.

Ported from MATLAB class by Fedor Iskhakov, Australian National University, 2016.
"""

using Roots: fzero

"""
    Polyline

A piecewise-linear function defined by grid points `(x, y)`.
"""
mutable struct Polyline
    x::Vector{Float64}
    y::Vector{Float64}
    label::String
end

Polyline() = Polyline(Float64[], Float64[], "")
Polyline(x, y) = Polyline(collect(Float64, x), collect(Float64, y), "")
Polyline(x, y, label) = Polyline(collect(Float64, x), collect(Float64, y), label)

"""Number of grid points."""
function Base.length(p::Polyline)
    @assert length(p.x) == length(p.y) "Polyline x/y length mismatch: $(length(p.x)) vs $(length(p.y))"
    return length(p.x)
end

"""Sort polyline by x values."""
function Base.sort(p::Polyline)
    idx = sortperm(p.x)
    return Polyline(p.x[idx], p.y[idx], p.label)
end

"""
    interpolate(p::Polyline, xq)

Linearly interpolate (with extrapolation) the polyline at query points `xq`.
Returns `(values, extrap_flag)`.
"""
function interpolate(p::Polyline, xq::AbstractVector)
    res = linear_interp_extrap(p.x, p.y, xq)
    extrap = .!(minimum(p.x) .<= xq .<= maximum(p.x))
    return res, extrap
end

function interpolate(p::Polyline, xq::Real)
    v, e = interpolate(p, [xq])
    return v[1], e[1]
end

"""
    interpolate(ps::Vector{Polyline}, xq)

Interpolate each polyline at query points.
Returns `(matrix, extrap_matrix)` where rows = polylines, cols = query points.
"""
function interpolate(ps::Vector{Polyline}, xq::AbstractVector)
    n = length(ps)
    m = length(xq)
    res = zeros(n, m)
    extrap = falses(n, m)
    for k in 1:n
        res[k, :], extrap[k, :] = interpolate(ps[k], xq)
    end
    return res, extrap
end

"""Linear interpolation with extrapolation (matches MATLAB's interp1 'linear','extrap')."""
function linear_interp_extrap(xp::Vector{Float64}, yp::Vector{Float64}, xq)
    n = length(xp)
    result = similar(xq, Float64)
    for (i, xv) in enumerate(xq)
        if n == 1
            result[i] = yp[1]
        elseif xv <= xp[1]
            # extrapolate left
            result[i] = yp[1] + (xv - xp[1]) * (yp[2] - yp[1]) / (xp[2] - xp[1])
        elseif xv >= xp[end]
            # extrapolate right
            result[i] = yp[end-1] + (xv - xp[end-1]) * (yp[end] - yp[end-1]) / (xp[end] - xp[end-1])
        else
            # find interval
            j = searchsortedlast(xp, xv)
            j = min(j, n - 1)
            t = (xv - xp[j]) / (xp[j+1] - xp[j])
            result[i] = yp[j] + t * (yp[j+1] - yp[j])
        end
    end
    return result
end

function linear_interp_extrap(xp::Vector{Float64}, yp::Vector{Float64}, xq::Real)
    return linear_interp_extrap(xp, yp, [xq])[1]
end

"""
    interpolate_matrix(p::Polyline, xq::Matrix)

Interpolate polyline at each element of a matrix, returning a same-shaped matrix.
"""
function interpolate_matrix(p::Polyline, xq::AbstractMatrix)
    res = similar(xq, Float64)
    for i in eachindex(xq)
        res[i] = linear_interp_extrap(p.x, p.y, xq[i])
    end
    return res
end

"""
    grow(p1::Polyline, p2::Polyline; front=false)

Concatenate `p2` to the end (or front if `front=true`) of `p1`.
"""
function grow(p1::Polyline, p2::Polyline; front::Bool=false)
    if front
        return Polyline(vcat(p2.x, p1.x), vcat(p2.y, p1.y), "$(p2.label) + $(p1.label)")
    else
        return Polyline(vcat(p1.x, p2.x), vcat(p1.y, p2.y), "$(p1.label) + $(p2.label)")
    end
end

"""
    inset(p::Polyline, xnew, ynew, j=length(p))

Insert point(s) after position `j` (0-based, so `j=0` inserts at front).
"""
function inset(p::Polyline, xnew, ynew, j::Int=length(p))
    xn = copy(p.x)
    yn = copy(p.y)
    xvec = isa(xnew, AbstractVector) ? collect(Float64, xnew) : [Float64(xnew)]
    yvec = isa(ynew, AbstractVector) ? collect(Float64, ynew) : [Float64(ynew)]
    # j is 0-based: j=0 means insert at front
    splice!(xn, j+1:j, xvec)
    splice!(yn, j+1:j, yvec)
    return Polyline(xn, yn, p.label)
end

"""
    thinout(p::Polyline, indx)

Remove points at the given 1-based indices.
"""
function thinout(p::Polyline, indx)
    keep = setdiff(1:length(p.x), indx)
    return Polyline(p.x[keep], p.y[keep], p.label)
end

"""
    polydiff(p1::Polyline, p2::Polyline; significance=5)

Return indices of points in `p1` that are not in `p2` (up to `10^-significance` rounding).
"""
function polydiff(p1::Polyline, p2::Polyline; significance::Int=5)
    factor = 10.0^significance
    x2set = Set(round.(p2.x .* factor) ./ factor)
    y2set = Set(round.(p2.y .* factor) ./ factor)
    x1r = round.(p1.x .* factor) ./ factor
    y1r = round.(p1.y .* factor) ./ factor
    return findall(i -> !(x1r[i] in x2set) || !(y1r[i] in y2set), 1:length(p1.x))
end

"""
    chop(p::Polyline, j; repeat=false)

Split polyline at index `j`. Returns `(first_part, second_part)`.
If `repeat=true`, the boundary point at `j` is included in both parts.
"""
function chop(p::Polyline, j::Int; repeat::Bool=false)
    j = min(j, length(p))
    res1 = Polyline(p.x[1:j], p.y[1:j], "$(p.label) (1:$j)")
    if repeat
        res2 = Polyline(p.x[j:end], p.y[j:end], "$(p.label) ($j:$(length(p)))")
    else
        res2 = Polyline(p.x[j+1:end], p.y[j+1:end], "$(p.label) ($(j+1):$(length(p)))")
    end
    return res1, res2
end

"""
    chop(ps::Vector{Polyline}, j; repeat=false)

Chop each polyline in the array.
"""
function chop(ps::Vector{Polyline}, j::Int; repeat::Bool=false)
    res1 = similar(ps)
    res2 = similar(ps)
    for k in eachindex(ps)
        res1[k], res2[k] = chop(ps[k], j; repeat=repeat)
    end
    return res1, res2
end

"""
    chop(ps::Matrix{Polyline}, j; repeat=false)

Chop each polyline in the matrix.
"""
function chop(ps::Matrix{Polyline}, j::Int; repeat::Bool=false)
    res1 = similar(ps)
    res2 = similar(ps)
    for k in eachindex(ps)
        res1[k], res2[k] = chop(ps[k], j; repeat=repeat)
    end
    return res1, res2
end

"""
    upper_envelope(ps::Vector{Polyline}; fullinterval=false)

Compute the upper envelope over an array of polylines.
Returns `(envelope, intersections)`.
"""
function upper_envelope(ps::Vector{Polyline}; fullinterval::Bool=false)
    # Filter out empty polylines
    ps = filter(p -> length(p) > 0, ps)
    if length(ps) == 1
        return ps[1], Polyline(Float64[], Float64[], "intersection points")
    end

    # Check lengths
    for p in ps; length(p); end

    # Collect all x points sorted
    allx = sort(unique(vcat([p.x for p in ps]...)))
    
    # Interpolate all lines at all points
    intr, extr = interpolate(ps, allx)
    
    if !fullinterval
        # Disregard points where at least one line is extrapolated
        mask = vec(sum(extr, dims=1)) .> 0
        intr = intr[:, .!mask]
        allx = allx[.!mask]
    else
        # Set extrapolated values to -Inf
        intr[extr] .= -Inf
    end
    
    n = length(allx)
    
    # Find lines on top at each point
    maxvals = maximum(intr, dims=1)
    
    # Build upper envelope
    res = Polyline([allx[1]], [maxvals[1]], "upper envelope")
    intersections = Polyline(Float64[], Float64[], "intersection points")
    
    # Find first top line at first point
    k0 = findfirst(intr[:, 1] .== maxvals[1])
    
    for j in 2:n
        k1 = findfirst(intr[:, j] .== maxvals[j])
        
        if k1 != k0
            ln1, ln2 = k0, k1
            pt1, pt2 = allx[j-1], allx[j]
            y1, extr1 = interpolate(ps[ln1], [pt1, pt2])
            y2, extr2 = interpolate(ps[ln2], [pt1, pt2])
            
            if all(.!extr1) && all(.!extr2) && all(abs.(y1 .- y2) .> 0)
                while true
                    pt3 = find_zero(x -> linear_interp_extrap(ps[ln2].x, ps[ln2].y, x) - 
                                         linear_interp_extrap(ps[ln1].x, ps[ln1].y, x), (pt1, pt2))
                    pt3f = linear_interp_extrap(ps[ln1].x, ps[ln1].y, pt3)
                    
                    # Check if there are lines above the found intersection
                    intr2, exrt2 = interpolate(ps, [pt3])
                    intr2[exrt2] .= -Inf
                    maxintr2 = maximum(intr2)
                    ln3 = findfirst(intr2[:] .== maxintr2)
                    
                    if ln3 == ln1 || ln3 == ln2
                        res = inset(res, pt3, pt3f)
                        intersections = inset(intersections, pt3, pt3f)
                        if ln2 == k1
                            break
                        else
                            ln1 = ln2
                            pt1 = pt3
                            ln2 = k1
                            pt2 = allx[j]
                        end
                    else
                        ln2 = ln3
                        pt2 = pt3
                    end
                end
            end
        end
        
        if any(abs.(ps[k1].x .- allx[j]) .< eps()) || j == n
            res = inset(res, allx[j], maxvals[j])
        end
        k0 = k1
    end
    
    return res, intersections
end

"""
    secondary_envelope(p::Polyline)

Compute the secondary envelope of the polyline.
Returns `(cleaned_polyline, removed_indices, new_dots)`.
"""
function secondary_envelope(p::Polyline)
    # Identify loop-back regions (where x decreases)
    ii = p.x[2:end] .> p.x[1:end-1]
    
    sections = Polyline[]
    cur = Polyline(copy(p.x), copy(p.y), p.label)
    
    while true
        first_val = ii[1]
        j = findfirst(ii .!= first_val)
        
        if isnothing(j)
            if !isempty(sections)
                push!(sections, cur)
            end
            break
        end
        
        s1, cur = chop(cur, j; repeat=true)
        push!(sections, s1)
        ii = ii[j:end]
    end
    
    if length(sections) > 1
        sections = sort.(sections)
        res, _ = upper_envelope(sections; fullinterval=true)
        indxremoved = polydiff(p, res; significance=10)
        newdots_idx = polydiff(res, p; significance=10)
        newdots = Polyline(res.x[newdots_idx], res.y[newdots_idx], "new dots")
    else
        res = Polyline(copy(p.x), copy(p.y), p.label)
        indxremoved = Int[]
        newdots = Polyline()
    end
    
    return res, indxremoved, newdots
end

"""
Model-free peak measurement between two bounds: center, height, FWHM and
area above a local straight-line baseline, the way a cursor-based "peak
height / half-band width" tool works in instrument software.
"""

# x ascending, as Float64 copies (data files often run high to low wavenumber)
function _ascending_xy(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    length(x) == length(y) || throw(ArgumentError("x and y must have the same length"))
    length(x) >= 2 || throw(ArgumentError("need at least 2 data points"))
    xs = collect(Float64, x)
    ys = collect(Float64, y)
    if !issorted(xs)
        p = sortperm(xs)
        xs = xs[p]
        ys = ys[p]
    end
    return xs, ys
end

# The bounds, in order and clipped to the data.
function _clip_window(xs::Vector{Float64}, a::Real, b::Real)
    lo, hi = minmax(Float64(a), Float64(b))
    lo = max(lo, xs[1])
    hi = min(hi, xs[end])
    hi > lo || throw(ArgumentError(
        "range [$(min(a, b)), $(max(a, b))] does not overlap the data [$(xs[1]), $(xs[end])]"))
    return lo, hi
end

# y at xq by linear interpolation (xs ascending, xq inside the data)
function _interp_y(xs::Vector{Float64}, ys::Vector{Float64}, xq::Float64)
    i = searchsortedlast(xs, xq)
    i <= 0 && return ys[1]
    i >= length(xs) && return ys[end]
    x1, x2 = xs[i], xs[i+1]
    x2 == x1 && return ys[i]
    return ys[i] + (ys[i+1] - ys[i]) * (xq - x1) / (x2 - x1)
end

# The points from lo to hi, with the spectrum interpolated at both ends.
function _window_points(xs::Vector{Float64}, ys::Vector{Float64}, lo::Float64, hi::Float64)
    inner = findall(xi -> lo < xi < hi, xs)
    wx = Float64[lo; xs[inner]; hi]
    wy = Float64[_interp_y(xs, ys, lo); ys[inner]; _interp_y(xs, ys, hi)]
    return wx, wy
end

function _trapz(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    s = 0.0
    for i in 2:length(x)
        s += 0.5 * (y[i] + y[i-1]) * (x[i] - x[i-1])
    end
    return s
end

# Mean of the spectrum over `n` point spacings centred on xq, interpolated so
# the value moves smoothly with xq; n = 1 is the interpolated value itself.
function _end_value(xs::Vector{Float64}, ys::Vector{Float64}, xq::Float64, n::Int)
    n <= 1 && return _interp_y(xs, ys, xq)
    dx = median(diff(xs))
    offsets = ((0:n-1) .- (n - 1) / 2) .* dx
    return mean(_interp_y(xs, ys, clamp(xq + o, xs[1], xs[end])) for o in offsets)
end

"""
    measure_peak(x, y, a, b; baseline=:line, direction=:up, endpoint_points=3)
    measure_peak(spec, a, b; kwargs...)

Measure the peak between two bounds `a` and `b` without fitting a model.

With `baseline=:line` (the default) a straight line is drawn between the
spectrum's values at the two bounds, and everything is measured above it,
so a peak on a sloped background gets the same FWHM and area as on a flat
one. `baseline=:none` measures from y = 0, for data whose baseline is
already removed. `direction=:down` measures a dip (transmittance,
reflectance) as a positive height and area.

The value of the line at each bound is the mean of the spectrum over
`endpoint_points` point spacings centred on the bound (1 = the interpolated
value at the bound), so noise moves the line less.

- `center`, `height`: the largest value above the line, refined by a
  parabola through the highest point and its two neighbours.
- `fwhm`, `left`, `right`: from the highest point, walk outward on each side
  to where the height above the line falls to half, interpolating between
  the two points that straddle it. A side that reaches its bound first is
  `NaN`, and so is `fwhm`; nothing is smoothed and the bound is never
  reported as a crossing.
- `area`: trapezoidal integral of the height above the line from `a` to
  `b`, with the spectrum interpolated at both bounds. Units are y units ×
  x units.

`warnings` lists what makes a number untrustworthy: half height not reached
on a side, another maximum between the bounds that rises above half
height, the highest point sitting on a bound, fewer than 3 points across
the FWHM, the line running above the spectrum (a bound on the flank of a
neighbouring band, so part of the area counts as negative), or no peak
above the line at all.

Returns a `NamedTuple` `(center, height, fwhm, left, right, area, window,
baseline_ends, direction, npoints, warnings)`, where `window` is the
bounds actually used (ordered and clipped to the data) and `baseline_ends`
the line's values at them (zeros for `baseline=:none`).

See also [`band_area`](@ref), [`calc_fwhm`](@ref), [`find_peaks`](@ref).

# Examples
```julia
x = 1600.0:0.5:1800.0
y = @. 0.6 / (1 + ((x - 1715) / 9)^2) + 0.1 + 4e-4 * (x - 1600)
m = measure_peak(x, y, 1660, 1770)
m.fwhm, m.area
```
"""
function measure_peak(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}, a::Real, b::Real;
                      baseline::Symbol=:line, direction::Symbol=:up, endpoint_points::Integer=3)
    baseline in (:line, :none) || throw(ArgumentError(
        "baseline must be :line or :none, got :$baseline"))
    direction in (:up, :down) || throw(ArgumentError(
        "direction must be :up or :down, got :$direction"))
    endpoint_points >= 1 || throw(ArgumentError("endpoint_points must be at least 1"))

    xs, ys = _ascending_xy(x, y)
    lo, hi = _clip_window(xs, a, b)
    wx, wy = _window_points(xs, ys, lo, hi)
    npoints = length(wx) - 2
    npoints >= 3 || throw(ArgumentError(
        "need at least 3 data points between the bounds, found $npoints"))

    ya, yb = baseline === :line ?
        (_end_value(xs, ys, lo, Int(endpoint_points)), _end_value(xs, ys, hi, Int(endpoint_points))) :
        (0.0, 0.0)
    line(xq) = ya + (yb - ya) * (xq - lo) / (hi - lo)
    s = direction === :up ? 1.0 : -1.0
    d = s .* (wy .- line.(wx))

    warnings = String[]
    area = _trapz(wx, d)
    # A bar placed on the flank of a neighbouring band lifts that end of the
    # line above the spectrum, and the stretch under it counts as negative
    # area. Say so, with how much, rather than report a small or negative area.
    below = _trapz(wx, min.(d, 0.0))
    above = _trapz(wx, max.(d, 0.0))
    if below < -0.02 * above
        pct = above > 0 ? round(Int, 100 * -below / above) : 100
        push!(warnings, "the baseline runs above the spectrum between the bounds, which subtracts $(pct)% " *
                        "from the area; move the bounds to where the band meets its baseline, or fit it with its neighbours")
    end

    imax = argmax(d)
    peak_height = d[imax]
    center = wx[imax]
    # rounding error on a straight line is not a peak
    if peak_height <= 1e-9 * max(maximum(abs, wy), floatmin(Float64))
        push!(warnings, "no peak above the baseline between the bounds")
        return (center=NaN, height=NaN, fwhm=NaN, left=NaN, right=NaN, area=area,
                window=(lo, hi), baseline_ends=(ya, yb), direction=direction,
                npoints=npoints, warnings=warnings)
    end
    if imax == 1 || imax == length(wx)
        push!(warnings, "the highest point is at a bound, so the peak is not between the bounds")
    else
        # vertex of the parabola through three (unevenly spaced) points
        x1, x2, x3 = wx[imax-1], wx[imax], wx[imax+1]
        d1, d2, d3 = d[imax-1], d[imax], d[imax+1]
        den = (x1 - x2) * (x1 - x3) * (x2 - x3)
        A = (x3 * (d2 - d1) + x2 * (d1 - d3) + x1 * (d3 - d2)) / den
        B = (x3^2 * (d1 - d2) + x2^2 * (d3 - d1) + x1^2 * (d2 - d3)) / den
        if A < 0
            xv = -B / (2A)
            if x1 <= xv <= x3
                center = xv
                C = d1 - A * x1^2 - B * x1
                peak_height = max(peak_height, A * xv^2 + B * xv + C)
            end
        end
    end
    half = peak_height / 2

    left = NaN
    for i in (imax-1):-1:1
        if d[i] <= half
            left = wx[i] + (half - d[i]) / (d[i+1] - d[i]) * (wx[i+1] - wx[i])
            break
        end
    end
    right = NaN
    for i in (imax+1):length(d)
        if d[i] <= half
            right = wx[i-1] + (d[i-1] - half) / (d[i-1] - d[i]) * (wx[i] - wx[i-1])
            break
        end
    end
    isnan(left) && push!(warnings, "half height not reached on the low-x side inside the bounds; widen them")
    isnan(right) && push!(warnings, "half height not reached on the high-x side inside the bounds; widen them")

    if !isnan(left) && !isnan(right)
        if any(i -> (wx[i] < left || wx[i] > right) && d[i] > half, eachindex(d))
            push!(warnings, "another maximum between the bounds rises above half height; the larger one is measured")
        end
        if count(xi -> left < xi < right, xs) < 3
            dx = median(diff(xs))
            push!(warnings, "fewer than 3 points across the FWHM: it is uncertain to about one point spacing ($(round(dx; sigdigits=3)))")
        end
    end

    return (center=center, height=peak_height, fwhm=right - left, left=left, right=right,
            area=area, window=(lo, hi), baseline_ends=(ya, yb), direction=direction,
            npoints=npoints, warnings=warnings)
end

function measure_peak(spec::AbstractSpectroscopyData, a::Real, b::Real; kwargs...)
    _check_1d(spec, "measure_peak")
    return measure_peak(xdata(spec), ydata(spec), a, b; kwargs...)
end

"""
Peak fitting for spectroscopy data.

Unified multi-peak fitting that works on any spectrum type.
"""

# =============================================================================
# Helpers
# =============================================================================

# Single source of truth for the known lineshape models. Per model:
#   name            display/storage name
#   nparams         parameters per peak
#   params          parameter names, fit-vector order
#   width_scale     width guess = width_scale · detected FWHP
#     (lorentzian: Γ is the FWHM; gaussian: σ is the std dev;
#      pseudo_voigt: σ is the HWHM of both components; fano: Γ is the
#      half width in the Lorentzian limit; voigt: see below)
#   fourth_p0       initial guess for the 4th parameter, given the detected
#                   FWHP (`nothing` for 3-parameter models)
#   amp_scale       amplitude guess = amp_scale(fwhp) · detected prominence
#     (1 where the first parameter is the peak height; pseudo_voigt's first
#      parameter is the AREA, so the height is divided by the height of the
#      unit-area profile at the starting width and mixing)
#
# Voigt start: the detected FWHP is split equally between the Gaussian and
# Lorentzian FWHM, w = fwhp / c, where c = (1 + 2.69269 + 2.42843 + 4.47163 +
# 0.07842 + 1)^(1/5) is Thompson's total-FWHM factor at fG = fL = w. Then
# σ = w / FWHM_FACTOR and γ = w / 2, so the starting profile has the detected
# width (σ = fwhp/FWHM_FACTOR with γ = fwhp/4 started 1.29× too wide).
const _VOIGT_EQUAL_SPLIT = (1 + 2.69269 + 2.42843 + 4.47163 + 0.07842 + 1)^(1 / 5)

# Height of a unit-area pseudo-Voigt (CurveFitModels convention: Gaussian and
# Lorentzian of common HWHM σ, mixed with η) at its centre.
_pseudo_voigt_unit_height(sigma, eta) =
    ((1 - eta) * sqrt(log(2) / π) + eta / π) / sigma

const _MODEL_INFO = IdDict{Function,NamedTuple}(
    lorentzian   => (name="lorentzian",   nparams=3, params=[:amplitude, :center, :fwhm],
                     width_scale=1.0,             fourth_p0=nothing,
                     amp_scale=fwhp -> 1.0),
    gaussian     => (name="gaussian",     nparams=3, params=[:amplitude, :center, :sigma],
                     width_scale=1 / FWHM_FACTOR, fourth_p0=nothing,
                     amp_scale=fwhp -> 1.0),
    pseudo_voigt => (name="pseudo_voigt", nparams=4, params=[:amplitude, :center, :sigma, :mixing],
                     width_scale=0.5,             fourth_p0=fwhp -> 0.5,
                     amp_scale=fwhp -> 1 / _pseudo_voigt_unit_height(0.5 * fwhp, 0.5)),
    voigt        => (name="voigt",        nparams=4, params=[:amplitude, :center, :sigma, :gamma],
                     width_scale=1 / (_VOIGT_EQUAL_SPLIT * FWHM_FACTOR),
                     fourth_p0=fwhp -> fwhp / (2 * _VOIGT_EQUAL_SPLIT),
                     amp_scale=fwhp -> 1.0),
    fano         => (name="fano",         nparams=4, params=[:amplitude, :center, :width, :q],
                     width_scale=0.5,             fourth_p0=fwhp -> 1.0,
                     amp_scale=fwhp -> 1.0),
)

# Model name for storage/reporting; unknown models keep their own name (no
# string matching — a user function called `my_gaussian` is not "gaussian").
_model_name(model::Function) =
    haskey(_MODEL_INFO, model) ? _MODEL_INFO[model].name : string(model)

_is_known_model(f::Function) = haskey(_MODEL_INFO, f)

function _n_peak_params(model::Function)
    haskey(_MODEL_INFO, model) ||
        throw(ArgumentError("Unknown model. Provide n_peak_params manually."))
    return _MODEL_INFO[model].nparams
end

function _peak_param_names(model::Function)
    haskey(_MODEL_INFO, model) ||
        throw(ArgumentError("Unknown model. Provide param_names manually."))
    return _MODEL_INFO[model].params
end

_width_guess(fwhp::Real, model::Function) =
    haskey(_MODEL_INFO, model) ? _MODEL_INFO[model].width_scale * fwhp : fwhp

_amplitude_guess(prominence::Real, fwhp::Real, model::Function) =
    haskey(_MODEL_INFO, model) ? _MODEL_INFO[model].amp_scale(fwhp) * prominence : prominence

function _peaks_to_p0(detected::Vector{PeakInfo}, x, y, model::Function; baseline_order::Int=1)
    npp = _n_peak_params(model)
    n_peaks = length(detected)
    n_baseline = baseline_order + 1

    p0 = similar(x, n_peaks * npp + n_baseline)

    for (i, pk) in enumerate(detected)
        offset = (i - 1) * npp
        p0[offset + 1] = _amplitude_guess(pk.prominence, pk.width, model)
        p0[offset + 2] = pk.position
        if npp >= 3
            p0[offset + 3] = _width_guess(pk.width, model)
        end
        if npp >= 4
            fourth = _MODEL_INFO[model].fourth_p0
            isnothing(fourth) || (p0[offset + 4] = fourth(pk.width))
        end
    end

    if baseline_order == 0
        p0[end] = minimum(y)
    else
        p0[end - baseline_order] = minimum(y)
        for j in 1:baseline_order
            p0[end - baseline_order + j] = 0.0
        end
    end

    return p0
end

# Normalization constants for the polynomial baseline basis. These are fixed
# by the FIT region; every later evaluation (predict on a wider grid, etc.)
# must reuse them, since the fitted baseline coefficients are tied to them.
function _baseline_norm(x::AbstractVector)
    x_mid = (x[1] + x[end]) / 2
    # abs: on a descending axis (wavenumber files) x[end] < x[1]
    x_range = abs(x[end] - x[1])
    x_range = x_range > 0 ? x_range : one(eltype(x))
    return x_mid, x_range
end

# `x_cache`: the fit grid, if known. Its normalized basis is precomputed once
# and reused whenever the model is evaluated on that same array (the objective
# calls it thousands of times); other grids fall back to computing x_norm.
function _build_multipeak_model(peak_fn::Function, n_peaks::Int, baseline_order::Int, npp::Int,
                                x_mid::Real, x_range::Real;
                                x_cache::Union{AbstractVector,Nothing}=nothing)
    cached_norm = isnothing(x_cache) ? nothing : (x_cache .- x_mid) ./ x_range
    function composite_model(p, x)
        y = similar(p, length(x))
        fill!(y, zero(eltype(p)))

        for i in 1:n_peaks
            offset = (i - 1) * npp
            peak_params = @view p[offset+1:offset+npp]
            y .+= peak_fn(peak_params, x)
        end

        baseline_start = n_peaks * npp + 1
        x_norm = (cached_norm !== nothing && x === x_cache) ? cached_norm :
                 (x .- x_mid) ./ x_range

        for j in 0:baseline_order
            c = p[baseline_start + j]
            y .+= c .* x_norm .^ j
        end

        return y
    end
    return composite_model
end

function _eval_baseline(coef_vec::AbstractVector, x::AbstractVector,
                        n_peaks::Int, npp::Int, baseline_order::Int,
                        x_mid::Real, x_range::Real)
    baseline_start = n_peaks * npp + 1
    x_norm = (x .- x_mid) ./ x_range

    y = zeros(eltype(coef_vec), length(x))
    for j in 0:baseline_order
        c = coef_vec[baseline_start + j]
        y .+= c .* x_norm .^ j
    end
    return y
end

# =============================================================================
# Core API
# =============================================================================

"""
    initial_peak_guesses(x, y; model=lorentzian, n_peaks=nothing, peaks=nothing,
                         baseline_order=1, min_prominence=0.05)
        -> (p0, n_peaks, peak_params, baseline_order)

Compute the automatic initial parameter vector that [`fit_peaks`](@ref) would
use for the same keywords, without running the fit.

Returns a named tuple:
- `p0::Vector{Float64}`: the full initial parameter vector, laid out as
  `n_peaks` blocks of per-peak parameters followed by `baseline_order + 1`
  polynomial baseline coefficients (constant first).
- `n_peaks::Int`: the resolved peak count (after auto-detection when the
  `n_peaks` keyword is `nothing`).
- `peak_params::Vector{Symbol}`: the per-peak parameter names, in the order
  they appear within each block.

The result can be edited and passed back to `fit_peaks` via its `p0` keyword,
which is how a GUI or script lets a user adjust individual initial guesses
while keeping automatic values for the rest.

`model` must be one of the built-in lineshapes (`lorentzian`, `gaussian`,
`pseudo_voigt`, `voigt`, `fano`); a custom function throws an `ArgumentError`,
because the parameter layout automatic guesses depend on cannot be inferred
from it. `fit_peaks` does accept a custom model when given an explicit `p0`.
"""
function initial_peak_guesses(x::AbstractVector, y::AbstractVector;
                              model::Function=lorentzian,
                              n_peaks::Union{Int, Nothing}=nothing,
                              peaks::Union{Vector{PeakInfo}, Nothing}=nothing,
                              baseline_order::Int=1,
                              min_prominence::Real=0.05)
    # Same preconditions as fit_peaks, so callers get an ArgumentError (not a
    # reduce-over-empty error from the detection internals) on degenerate input.
    length(x) == length(y) || throw(ArgumentError("x and y must have same length"))
    length(x) < 5 && throw(ArgumentError("Need at least 5 data points"))

    # Automatic guesses need the model's parameter layout — how many parameters
    # a peak takes, which slot holds the width, and how a detected FWHM maps
    # onto it. None of that can be inferred from an arbitrary function, and
    # assuming a 3-parameter amplitude/center/width layout would silently
    # produce a wrong-length or wrong-order p0. Custom lineshapes are still
    # fittable: pass an explicit p0 to `fit_peaks`.
    _is_known_model(model) || throw(ArgumentError(
        "initial_peak_guesses needs a known lineshape (lorentzian, gaussian, " *
        "pseudo_voigt, voigt, fano) to lay out the parameter vector; got $model. " *
        "For a custom model, pass your own p0 to fit_peaks."))

    x_f = collect(Float64, x)
    y_f = collect(Float64, y)

    # Defensive copy: the trim path below sorts `detected` in place, and
    # the caller's `peaks` vector must not be reordered behind their back.
    detected = if !isnothing(peaks)
        copy(peaks)
    else
        find_peaks(x_f, y_f; min_prominence=min_prominence)
    end

    if !isnothing(n_peaks)
        if length(detected) < n_peaks
            detected = _synthesize_peak_guesses(x_f, y_f, n_peaks, detected)
        elseif length(detected) > n_peaks
            sort!(detected, by=p -> p.prominence, rev=true)
            detected = detected[1:n_peaks]
            sort!(detected, by=p -> p.position)
        end
    else
        n_peaks = max(1, length(detected))
        if isempty(detected)
            detected = _synthesize_peak_guesses(x_f, y_f, 1, detected)
        end
    end

    p0 = collect(Float64, _peaks_to_p0(detected, x_f, y_f, model; baseline_order=baseline_order))
    param_names = copy(_peak_param_names(model))

    return (p0=p0, n_peaks=n_peaks, peak_params=param_names, baseline_order=baseline_order)
end

"""
    fit_peaks(x, y; kwargs...) -> MultiPeakFitResult
    fit_peaks(spec::AbstractSpectroscopyData, region; kwargs...) -> MultiPeakFitResult
    fit_peaks(spec::AbstractSpectroscopyData; kwargs...) -> MultiPeakFitResult

Fit one or more peaks in spectroscopy data.

Automatic initial guesses come from [`initial_peak_guesses`](@ref); pass
`p0` (a full parameter vector in the same layout) to override them.
"""
function fit_peaks(x::AbstractVector, y::AbstractVector;
                   model::Function=lorentzian,
                   n_peaks::Union{Int, Nothing}=nothing,
                   peaks::Union{Vector{PeakInfo}, Nothing}=nothing,
                   p0::Union{Vector, Nothing}=nothing,
                   baseline_order::Int=1,
                   min_prominence::Real=0.05,
                   sample_id::String="")

    length(x) == length(y) || throw(ArgumentError("x and y must have same length"))
    length(x) < 5 && throw(ArgumentError("Need at least 5 data points"))

    x_f = collect(Float64, x)
    y_f = collect(Float64, y)
    region = (Float64(x_f[1]), Float64(x_f[end]))

    npp = _is_known_model(model) ? _n_peak_params(model) : 3

    if !isnothing(p0)
        n_baseline = baseline_order + 1
        if isnothing(n_peaks)
            n_peaks_inferred = (length(p0) - n_baseline) / npp
            if n_peaks_inferred != round(Int, n_peaks_inferred)
                throw(ArgumentError("p0 length $(length(p0)) inconsistent with $npp params/peak + $n_baseline baseline params"))
            end
            n_peaks = round(Int, n_peaks_inferred)
        else
            expected = n_peaks * npp + n_baseline
            length(p0) == expected || throw(ArgumentError(
                "p0 has $(length(p0)) entries but n_peaks=$n_peaks with $npp params/peak " *
                "+ $n_baseline baseline params requires $expected"))
        end
        p0_use = collect(Float64, p0)
    else
        guesses = initial_peak_guesses(x_f, y_f; model=model, n_peaks=n_peaks,
                                       peaks=peaks, baseline_order=baseline_order,
                                       min_prominence=min_prominence)
        n_peaks = guesses.n_peaks
        p0_use = guesses.p0
    end

    x_mid, x_range = _baseline_norm(x_f)
    composite = _build_multipeak_model(model, n_peaks, baseline_order, npp, x_mid, x_range;
                                       x_cache=x_f)
    prob = NonlinearCurveFitProblem(composite, p0_use, x_f, y_f)
    sol = solve(prob, _FIT_ALG)

    p = coef(sol)
    p_err = stderror(sol)
    ci_vals = confint(sol)
    cov = try
        Matrix{Float64}(vcov(sol))
    catch
        fill(NaN, length(p), length(p))
    end

    # Width parameters (index 3 per peak) must be non-negative. For symmetric
    # lineshapes abs() gives the identical curve; fano is NOT symmetric in Γ —
    # flipping Γ mirrors the asymmetry, which is equivalent to q → −q, so q
    # (param 4) is negated along with it. Voigt is symmetric in γ (param 4)
    # separately, so a negative γ is also flipped.
    flip_q = model === fano
    flip_p4 = model === voigt
    for i in 1:n_peaks
        base = (i - 1) * npp
        wi = base + 3
        if p[wi] < 0
            p[wi] = -p[wi]
            lo, hi = ci_vals[wi]
            ci_vals[wi] = (-hi, -lo)
            _flip_cov!(cov, wi)
            if flip_q
                qi = base + 4
                p[qi] = -p[qi]
                lo, hi = ci_vals[qi]
                ci_vals[qi] = (-hi, -lo)
                _flip_cov!(cov, qi)
            end
        end
        if flip_p4 && p[base + 4] < 0
            gi = base + 4
            p[gi] = -p[gi]
            lo, hi = ci_vals[gi]
            ci_vals[gi] = (-hi, -lo)
            _flip_cov!(cov, gi)
        end
    end

    ss_res = rss(sol)
    ss_tot = sum((y_f .- mean(y_f)).^2)
    r_squared = ss_tot > 0 ? 1 - ss_res / ss_tot : 0.0
    mse_val = mse(sol)

    model_name = _is_known_model(model) ? _model_name(model) : string(model)
    param_names = _is_known_model(model) ? _peak_param_names(model) : [Symbol("p$i") for i in 1:npp]

    peak_results = PeakFitResult[]
    for i in 1:n_peaks
        offset = (i - 1) * npp
        pk_vals = collect(p[offset+1:offset+npp])
        pk_errs = collect(p_err[offset+1:offset+npp])
        pk_ci = collect(ci_vals[offset+1:offset+npp])

        pk_r2 = r_squared

        push!(peak_results, PeakFitResult(
            copy(param_names),
            pk_vals, pk_errs, pk_ci,
            pk_r2, ss_res, mse_val,
            length(x_f), region, model_name, sample_id
        ))
    end

    n_baseline = baseline_order + 1
    baseline_start = n_peaks * npp + 1
    bl_params = collect(p[baseline_start:baseline_start + n_baseline - 1])

    return MultiPeakFitResult(
        peak_results, bl_params, baseline_order,
        r_squared, ss_res, mse_val,
        length(x_f), region, sample_id,
        collect(p), model, npp, x_f, y_f,
        x_mid, x_range, cov
    )
end

# A parameter's sign flipped (p → −p): its covariances with every other
# parameter change sign; its variance does not.
function _flip_cov!(cov::AbstractMatrix, i::Int)
    cov[i, :] .*= -1
    cov[:, i] .*= -1
    return cov
end

# Dispatch for raw vectors with a fit region. Restricts data to `region` then
# delegates to the 2-argument core.
function fit_peaks(x::AbstractVector, y::AbstractVector, region::Tuple{Real, Real}; kwargs...)
    length(x) == length(y) || throw(ArgumentError("x and y must have same length"))

    mask = region[1] .<= x .<= region[2]
    x_r = x[mask]
    y_r = y[mask]

    length(x_r) < 10 && throw(ArgumentError(
        "Region $(region) contains only $(length(x_r)) points. Need at least 10."))

    return fit_peaks(x_r, y_r; kwargs...)
end

# Dispatch for AbstractSpectroscopyData with region
function fit_peaks(spec::AbstractSpectroscopyData, region::Tuple{Real, Real}; kwargs...)
    _check_1d(spec, "fit_peaks")
    x_full = xdata(spec)
    y_full = ydata(spec)

    mask = region[1] .<= x_full .<= region[2]
    x = x_full[mask]
    y = y_full[mask]

    if length(x) < 10
        throw(ArgumentError(
            "Region $(region) contains only $(length(x)) points. Need at least 10."))
    end

    sid = get(kwargs, :sample_id, "")

    return fit_peaks(x, y; sample_id=sid, kwargs...)
end

# Dispatch for AbstractSpectroscopyData without region (full range)
function fit_peaks(spec::AbstractSpectroscopyData; kwargs...)
    _check_1d(spec, "fit_peaks")
    x = xdata(spec)
    y = ydata(spec)

    sid = get(kwargs, :sample_id, "")

    return fit_peaks(x, y; sample_id=sid, kwargs...)
end

# =============================================================================
# Predict / Decomposition
# =============================================================================

function predict(r::MultiPeakFitResult)
    composite = _build_multipeak_model(r._peak_fn, length(r.peaks), r.baseline_order,
                                       r._n_peak_params, r._x_mid, r._x_range)
    return composite(r._coef, r._x)
end

function predict(r::MultiPeakFitResult, x::AbstractVector)
    composite = _build_multipeak_model(r._peak_fn, length(r.peaks), r.baseline_order,
                                       r._n_peak_params, r._x_mid, r._x_range)
    return composite(r._coef, collect(Float64, x))
end

"""
    predict_peak(result::MultiPeakFitResult, i::Int) -> Vector
    predict_peak(result::MultiPeakFitResult, i::Int, x::AbstractVector) -> Vector

Evaluate the `i`-th peak of a multi-peak fit, excluding the baseline. Without `x`,
the peak is evaluated on the original fit region. Pass a custom `x` to evaluate
elsewhere (e.g., for plotting on a wider range).
"""
function predict_peak(r::MultiPeakFitResult, i::Int)
    return predict_peak(r, i, r._x)
end

function predict_peak(r::MultiPeakFitResult, i::Int, x::AbstractVector)
    1 <= i <= length(r.peaks) || throw(BoundsError(r.peaks, i))
    npp = r._n_peak_params
    offset = (i - 1) * npp
    peak_params = r._coef[offset+1:offset+npp]
    return r._peak_fn(peak_params, collect(Float64, x))
end

"""
    predict_baseline(result::MultiPeakFitResult) -> Vector
    predict_baseline(result::MultiPeakFitResult, x::AbstractVector) -> Vector

Evaluate the polynomial baseline component of a multi-peak fit. Without `x`,
the baseline is evaluated on the original fit region. Pass a custom `x` to
evaluate on a different range.
"""
function predict_baseline(r::MultiPeakFitResult)
    return _eval_baseline(r._coef, r._x, length(r.peaks), r._n_peak_params, r.baseline_order,
                          r._x_mid, r._x_range)
end

function predict_baseline(r::MultiPeakFitResult, x::AbstractVector)
    return _eval_baseline(r._coef, collect(Float64, x), length(r.peaks), r._n_peak_params,
                          r.baseline_order, r._x_mid, r._x_range)
end

# data − fit, the package-wide residual convention
function residuals(r::MultiPeakFitResult)
    return r._y .- predict(r)
end

# =============================================================================
# Internal helpers
# =============================================================================

function _synthesize_peak_guesses(x, y, n_peaks::Int, detected::Vector{PeakInfo})
    result = copy(detected)
    n_existing = length(result)

    if n_existing >= n_peaks
        return result[1:n_peaks]
    end

    x_min, x_max = extrema(x)
    data_range = maximum(y) - minimum(y)

    n_needed = n_peaks - n_existing
    existing_positions = [p.position for p in result]

    for _ in 1:n_needed
        all_positions = sort(vcat(existing_positions, [x_min, x_max]))
        gaps = diff(all_positions)
        max_gap_idx = argmax(gaps)
        new_pos = (all_positions[max_gap_idx] + all_positions[max_gap_idx + 1]) / 2

        idx = argmin(abs.(x .- new_pos))

        est_width = gaps[max_gap_idx] / 4

        push!(result, PeakInfo(
            x[idx],
            y[idx],
            data_range * 0.1,
            est_width,
            (x[idx] - est_width/2, x[idx] + est_width/2),
            idx
        ))
        push!(existing_positions, new_pos)
    end

    sort!(result, by=p -> p.position)
    return result
end


# =============================================================================
# Derived quantities of a fitted peak, with errors
# =============================================================================

# FWHM, height and area of one peak from its parameter vector `q`, by model
# (CurveFitModels conventions; see `_peak_fwhm` in plmap.jl):
#   lorentzian    [A, x₀, Γ]       Γ is the FWHM; area AπΓ/2
#   gaussian      [A, x₀, σ]       FWHM 2√(2ln2)σ; area Aσ√(2π)
#   pseudo_voigt  [S, x₀, σ, η]    S is the AREA; σ the HWHM of both parts
#   voigt         [A, x₀, σ, γ]    A is the height; Thompson et al. (1987)
#                                  FWHM; area A / (height of the unit-area mix)
#   fano          [A, x₀, Γ, q]    no FWHM or area: the profile tends to A
#                                  away from x₀, so neither is defined
function _voigt_fwhm_eta(σ, γ)
    fG = abs(σ) * FWHM_FACTOR
    fL = 2 * abs(γ)
    fV = (fG^5 + 2.69269 * fG^4 * fL + 2.42843 * fG^3 * fL^2 + 4.47163 * fG^2 * fL^3 +
          0.07842 * fG * fL^4 + fL^5)^(1 / 5)
    r = fL / fV
    η = clamp(1.36603 * r - 0.47719 * r^2 + 0.11116 * r^3, 0.0, 1.0)
    return fV, η
end

function _derived(model::AbstractString, what::Symbol, q::AbstractVector)
    if model == "lorentzian"
        A, _, Γ = q
        what === :fwhm && return abs(Γ)
        what === :height && return A
        return A * π * abs(Γ) / 2
    elseif model == "gaussian"
        A, _, σ = q
        what === :fwhm && return abs(σ) * FWHM_FACTOR
        what === :height && return A
        return A * abs(σ) * sqrt(2π)
    elseif model == "pseudo_voigt"
        S, _, σ, η = q
        what === :fwhm && return 2 * abs(σ)
        what === :height && return S * _pseudo_voigt_unit_height(abs(σ), clamp(η, 0.0, 1.0))
        return S
    elseif model == "voigt"
        A, _, σ, γ = q
        fV, η = _voigt_fwhm_eta(σ, γ)
        what === :fwhm && return fV
        what === :height && return A
        unit_height = (1 - η) / (fV / FWHM_FACTOR * sqrt(2π)) + η / (π * fV / 2)
        return A / unit_height
    elseif model == "fano"
        what === :height && return q[1] * (1 + q[4]^2)   # the maximum, at x₀ + Γ/q
        return NaN
    end
    return NaN
end

# value and standard error of f(q) by the delta method, with the full
# covariance block of the peak's parameters (central differences).
function _with_error(f, q::AbstractVector, Σ::AbstractMatrix)
    v = f(q)
    isfinite(v) || return (value=v, err=NaN)
    any(isnan, Σ) && return (value=v, err=NaN)
    g = similar(q, Float64)
    for k in eachindex(q)
        h = max(abs(q[k]), 1.0) * 1e-6
        up = copy(q); up[k] += h
        dn = copy(q); dn[k] -= h
        g[k] = (f(up) - f(dn)) / (2h)
    end
    var = g' * Σ * g
    return (value=v, err=var >= 0 ? sqrt(var) : NaN)
end

function _peak_block(r::MultiPeakFitResult, i::Int)
    1 <= i <= length(r.peaks) || throw(BoundsError(r.peaks, i))
    npp = r._n_peak_params
    idx = (i - 1) * npp + 1:i * npp
    return collect(Float64, r._coef[idx]), r._vcov[idx, idx]
end

"""
    fitted_fwhm(result::MultiPeakFitResult, i) -> (value, err)
    fitted_height(result::MultiPeakFitResult, i) -> (value, err)
    fitted_area(result::MultiPeakFitResult, i) -> (value, err)

FWHM, height and area of the `i`-th fitted peak (baseline excluded), in the
units of the data, with standard errors propagated from the fit's full
covariance (so the correlation between, say, amplitude and width is
accounted for). The area is the analytic integral of the lineshape:
AπΓ/2 for a Lorentzian, Aσ√(2π) for a Gaussian, the area parameter of a
pseudo-Voigt, and A over the unit-area height for a Voigt. A Fano profile
has no FWHM or area (it tends to a constant away from its center): both are
`NaN`. Errors are `NaN` when the fit gave no covariance.
"""
fitted_fwhm(r::MultiPeakFitResult, i::Int) = _fitted(r, i, :fwhm)
fitted_height(r::MultiPeakFitResult, i::Int) = _fitted(r, i, :height)
fitted_area(r::MultiPeakFitResult, i::Int) = _fitted(r, i, :area)

function _fitted(r::MultiPeakFitResult, i::Int, what::Symbol)
    q, Σ = _peak_block(r, i)
    model = r.peaks[i].model
    return _with_error(p -> _derived(model, what, p), q, Σ)
end

"""
    baseline_stderror(result::MultiPeakFitResult) -> Vector{Float64}

Standard errors of the polynomial baseline coefficients `result.baseline_params`
(constant first), on the normalized variable u = (x − x_mid) / x_range that the
fit used. `NaN` where the fit gave no covariance.
"""
function baseline_stderror(r::MultiPeakFitResult)
    start = length(r.peaks) * r._n_peak_params + 1
    idx = start:start + r.baseline_order
    return [sqrt(max(r._vcov[k, k], 0.0)) for k in idx]
end

"""
    baseline_normalization(result::MultiPeakFitResult) -> (x_mid, x_range)

The constants of the baseline's variable u = (x − x_mid) / x_range: the
baseline is c₀ + c₁u + c₂u² with `result.baseline_params` = [c₀, c₁, c₂].
"""
baseline_normalization(r::MultiPeakFitResult) = (x_mid=r._x_mid, x_range=r._x_range)

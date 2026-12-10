# Derived quantities of fitted peaks (FWHM, height, area) with errors from
# the full covariance, and the baseline coefficients' errors.
using Test, OpticalSpectroscopy, Random, Statistics

@testset "fitted FWHM, height and area with errors" begin
    x = collect(1650.0:0.5:1780.0)
    truth = Dict(
        lorentzian => (p=[1.0, 1715.0, 18.0], fwhm=18.0, area=1.0 * π * 18 / 2, height=1.0),
        gaussian => (p=[1.0, 1715.0, 22 / 2.354820045], fwhm=22.0, area=1.0 * 22 / 2.354820045 * sqrt(2π), height=1.0),
        pseudo_voigt => (p=[20.0, 1715.0, 10.0, 0.4], fwhm=20.0, area=20.0, height=NaN),
        voigt => (p=[1.0, 1715.0, 5.0, 6.0], fwhm=NaN, area=NaN, height=1.0),
    )
    for (model, t) in truth
        y = model(t.p, x) .+ 0.05 .+ 2e-4 .* (x .- 1715)
        r = fit_peaks(x, y; model=model, n_peaks=1, baseline_order=1)
        f = fitted_fwhm(r, 1); a = fitted_area(r, 1); h = fitted_height(r, 1)
        isnan(t.fwhm) || @test f.value ≈ t.fwhm rtol = 1e-4
        isnan(t.area) || @test a.value ≈ t.area rtol = 1e-4
        isnan(t.height) || @test h.value ≈ t.height rtol = 1e-4
        # Noise-free: the errors are tiny but finite
        @test isfinite(f.err) && isfinite(a.err)
        # The area equals the numerical integral of the fitted component
        xx = collect(1000.0:0.05:2400.0)
        comp = predict_peak(r, 1, xx)
        @test sum(comp) * 0.05 ≈ a.value rtol = 2e-2
    end
    # Voigt: FWHM is the width at half height of the evaluated profile
    rv = fit_peaks(x, voigt([1.0, 1715.0, 5.0, 6.0], x); model=voigt, n_peaks=1, baseline_order=0)
    xx = collect(1600.0:0.001:1830.0)
    yy = predict_peak(rv, 1, xx)
    above = xx[yy .>= maximum(yy) / 2]
    @test fitted_fwhm(rv, 1).value ≈ last(above) - first(above) rtol = 2e-3

    # Fano: no FWHM or area
    rf = fit_peaks(x, fano([0.3, 1715.0, 8.0, 2.0], x) .+ 0.1; model=fano, n_peaks=1, baseline_order=0)
    @test isnan(fitted_fwhm(rf, 1).value) && isnan(fitted_area(rf, 1).value)
end

@testset "propagated errors match the scatter over noise" begin
    rng = MersenneTwister(7)
    x = collect(1650.0:1.0:1780.0)
    clean = lorentzian([1.0, 1715.0, 18.0], x) .+ 0.05 .+ 2e-4 .* (x .- 1715)
    areas = Float64[]; fwhms = Float64[]; reported_a = Float64[]; reported_f = Float64[]
    c1 = Float64[]; reported_c1 = Float64[]
    for _ in 1:150
        r = fit_peaks(x, clean .+ 0.01 .* randn(rng, length(x)); model=lorentzian, n_peaks=1, baseline_order=1)
        push!(areas, fitted_area(r, 1).value); push!(reported_a, fitted_area(r, 1).err)
        push!(fwhms, fitted_fwhm(r, 1).value); push!(reported_f, fitted_fwhm(r, 1).err)
        push!(c1, r.baseline_params[2]); push!(reported_c1, baseline_stderror(r)[2])
    end
    @test std(areas) ≈ median(reported_a) rtol = 0.25
    @test std(fwhms) ≈ median(reported_f) rtol = 0.25
    @test std(c1) ≈ median(reported_c1) rtol = 0.25
    # Ignoring the A–Γ correlation would overstate the area error: the
    # propagated error must be smaller than the uncorrelated sum.
    r = fit_peaks(x, clean .+ 0.01 .* randn(rng, length(x)); model=lorentzian, n_peaks=1, baseline_order=1)
    A, Γ = r[1][:amplitude], r[1][:fwhm]
    uncorrelated = sqrt((π * Γ.value / 2 * A.err)^2 + (π * A.value / 2 * Γ.err)^2)
    @test fitted_area(r, 1).err < uncorrelated
end

@testset "baseline normalization and errors" begin
    x = collect(0.0:1.0:100.0)
    r = fit_peaks(x, gaussian([1.0, 50.0, 5.0], x) .+ 0.2 .+ 0.003 .* x; model=gaussian, n_peaks=1, baseline_order=1)
    n = baseline_normalization(r)
    @test n.x_mid == 50.0 && n.x_range == 100.0
    # c₀ + c₁u with u = (x − 50)/100: c₀ = 0.2 + 0.15, c₁ = 0.3
    @test r.baseline_params ≈ [0.35, 0.3] atol = 1e-6
    @test length(baseline_stderror(r)) == 2
    # A descending axis (wavenumber files) normalizes by the same span
    xd = reverse(x)
    rd = fit_peaks(xd, gaussian([1.0, 50.0, 5.0], xd) .+ 0.2 .+ 0.003 .* xd; model=gaussian, n_peaks=1, baseline_order=1)
    @test baseline_normalization(rd).x_range == 100.0
    @test rd.baseline_params ≈ [0.35, 0.3] atol = 1e-6
    # A result built without a covariance has NaN errors, not an error
    r0 = MultiPeakFitResult(r.peaks, r.baseline_params, r.baseline_order, r.r_squared, r.rss, r.mse,
                            r.npoints, r.region, r.sample_id, r._coef, r._peak_fn, r._n_peak_params,
                            r._x, r._y, r._x_mid, r._x_range)
    @test isnan(fitted_area(r0, 1).err) && fitted_area(r0, 1).value ≈ fitted_area(r, 1).value
end

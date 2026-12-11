using Test
using OpticalSpectroscopy

@testset "measure_peak and baseline-aware band_area" begin
    lor(x, x0, A, Γ) = A * (Γ / 2)^2 / ((x - x0)^2 + (Γ / 2)^2)
    gau(x, x0, A, fwhm) = A * exp(-4log(2) * (x - x0)^2 / fwhm^2)
    x = collect(1500.0:0.25:1900.0)

    @testset "Gaussian on flat, offset and sloped baselines" begin
        A, x0, w = 0.6, 1715.0, 20.0
        true_area = A * w / (2 * sqrt(log(2) / π))   # A·w·√(π/(4 ln 2))
        for bg in (x -> 0.0, x -> 0.2, x -> 0.1 + 1e-3 * (x - 1500))
            y = gau.(x, x0, A, w) .+ bg.(x)
            m = measure_peak(x, y, 1650, 1780)   # ±3.25 FWHM: the Gaussian is ~0 at the bounds
            @test m.center ≈ x0 atol = 0.05
            @test m.height ≈ A rtol = 0.01
            @test m.fwhm ≈ w rtol = 0.01
            @test m.area ≈ true_area rtol = 0.01
            @test isempty(m.warnings)
            @test band_area(x, y, 1650, 1780; baseline=:line) ≈ true_area rtol = 0.01
        end
    end

    @testset "Lorentzian on a sloped baseline" begin
        A, x0, Γ = 0.5, 1700.0, 10.0
        y = lor.(x, x0, A, Γ) .+ 0.3 .- 5e-4 .* (x .- 1500)
        m = measure_peak(x, y, 1500, 1900)    # ±20Γ: tails are 0.06% of the height
        @test m.fwhm ≈ Γ rtol = 0.01
        @test m.center ≈ x0 atol = 0.05
        # analytic area inside ±20Γ is A·Γ·atan(40); the line through the
        # tails at the bounds (A/1601 high) takes its trapezoid off that
        @test m.area ≈ A * Γ * atan(40) - A / 1601 * 400 rtol = 0.005
        # bounds inside the tails: the line sits on the tails, so FWHM comes out low
        near = measure_peak(x, y, 1680, 1720)
        @test near.fwhm < Γ
        @test isempty(near.warnings)
    end

    @testset "same answer from a descending axis" begin
        y = gau.(x, 1715.0, 0.6, 20.0) .+ 0.1
        m1 = measure_peak(x, y, 1650, 1780)
        m2 = measure_peak(reverse(x), reverse(y), 1780, 1650)
        @test m1.fwhm ≈ m2.fwhm
        @test m1.area ≈ m2.area
        @test m1.center ≈ m2.center
    end

    @testset "dip (transmittance)" begin
        y = 0.9 .- gau.(x, 1715.0, 0.4, 20.0)
        m = measure_peak(x, y, 1650, 1780; direction=:down)
        @test m.height ≈ 0.4 rtol = 0.01
        @test m.fwhm ≈ 20.0 rtol = 0.01
        @test m.area > 0
        up = measure_peak(x, y, 1650, 1780)
        @test !isempty(up.warnings)
    end

    @testset "baseline = :none measures from zero" begin
        y = gau.(x, 1715.0, 0.6, 20.0) .+ 0.2
        m = measure_peak(x, y, 1650, 1780; baseline=:none)
        @test m.height ≈ 0.8 rtol = 0.01
        @test m.baseline_ends == (0.0, 0.0)
    end

    @testset "half height not reached inside the bounds" begin
        y = gau.(x, 1715.0, 0.6, 20.0)
        m = measure_peak(x, y, 1712, 1760; baseline=:none)
        @test isnan(m.left)
        @test isnan(m.fwhm)
        @test !isnan(m.right)
        @test any(occursin("low-x side", w) for w in m.warnings)
    end

    @testset "two maxima between the bounds" begin
        y = gau.(x, 1700.0, 0.6, 10.0) .+ gau.(x, 1740.0, 0.4, 10.0)
        m = measure_peak(x, y, 1660, 1780)
        @test m.center ≈ 1700.0 atol = 0.1
        @test m.fwhm ≈ 10.0 rtol = 0.02
        @test any(occursin("another maximum", w) for w in m.warnings)
    end

    @testset "undersampled peak" begin
        xc = collect(1500.0:4.0:1900.0)
        y = gau.(xc, 1702.0, 0.6, 6.0)
        m = measure_peak(xc, y, 1660, 1740)
        @test any(occursin("fewer than 3 points", w) for w in m.warnings)
    end

    @testset "no peak, and bad input" begin
        y = 0.1 .+ 1e-3 .* (x .- 1500)
        m = measure_peak(x, y, 1650, 1780)
        @test isnan(m.fwhm)
        @test !isempty(m.warnings)
        @test_throws ArgumentError measure_peak(x, y, 1700, 1700.5)
        @test_throws ArgumentError measure_peak(x, y, 1000, 1100)
        @test_throws ArgumentError measure_peak(x, y, 1650, 1780; baseline=:spline)
        @test_throws ArgumentError measure_peak(x, y, 1650, 1780; direction=:sideways)
    end

    @testset "area moves smoothly as a bound moves" begin
        y = gau.(x, 1715.0, 0.6, 20.0)
        a1 = band_area(x, y, 1650.0, 1715.0)
        a2 = band_area(x, y, 1650.0, 1715.1)   # between two data points
        @test 0 < a2 - a1 < 0.6 * 0.1 + 1e-9
    end

    @testset "Spectrum form" begin
        y = gau.(x, 1715.0, 0.6, 20.0) .+ 0.1
        s = Spectrum(x, y)
        @test measure_peak(s, 1650, 1780).fwhm ≈ measure_peak(x, y, 1650, 1780).fwhm
        @test band_area(s, 1650, 1780; baseline=:line) ≈ band_area(x, y, 1650, 1780; baseline=:line)
    end

    @testset "calc_fwhm reports NaN instead of the data edge" begin
        y = gau.(x, 1505.0, 1.0, 40.0)    # left half falls off the data
        r = calc_fwhm(x, y; smooth_window=1)
        @test isnan(r.fwhm)
        @test isnan(r.bounds[1])
    end
    @testset "a bound on a neighbour's flank is flagged, not silently subtracted" begin
        xs = collect(1600.0:1.0:1800.0)
        y = lor.(xs, 1700.0, 1.0, 12.0) .+ lor.(xs, 1726.0, 0.2, 10.0)
        flank = measure_peak(xs, y, 1710, 1760)      # left bound 10 up the big band's side
        @test flank.area < 0
        @test any(occursin("baseline runs above the spectrum", w) for w in flank.warnings)
        # from the valley, a line out to 1760 still runs above the shoulder's
        # far flank; ending where it touches the curve (tangent) does not
        @test any(occursin("baseline runs above", w) for w in measure_peak(xs, y, 1718, 1760).warnings)
        tangent = measure_peak(xs, y, 1718, 1739)
        @test tangent.area > 0
        @test !any(occursin("baseline runs above", w) for w in tangent.warnings)
    end
end

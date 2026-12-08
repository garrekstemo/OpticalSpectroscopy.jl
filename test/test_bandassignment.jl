@testset "Band assignment" begin
    t = default_band_table()

    @testset "Bundled table is well formed" begin
        @test length(t) >= 50
        for e in t.entries
            @test e.range[1] <= e.range[2]
            @test e.range[1] > 0
            @test haskey(t.sources, e.source)
            @test !isempty(e.mode) && !isempty(e.name) && !isempty(e.group)
            @test e.shape in (:line, :sharp, :broad, :very_broad)
            @test 0 <= e.ir <= 5 && 0 <= e.raman <= 5
            @test e.ir + e.raman > 0                  # observable somewhere
            @test all(p -> haskey(t, p), e.partners)
            e.checked && e.source == "larkin2018" && @test !isempty(e.ref)
            e.dispersion != 0 && @test e.laser_nm > 0
        end
        # Partners within a group point back to the group
        for e in t.entries, p in e.partners
            @test t[p].group == e.group
        end
    end

    @testset "Loading rejects bad entries" begin
        mktempdir() do dir
            bad(body) = (f = joinpath(dir, "b.toml"); write(f, "[sources]\nx = \"X\"\n[[band]]\n" * body); f)
            ok = "id=\"a\"\nmode=\"m\"\nname=\"n\"\nrange=[100,200]\nir=\"s\"\nraman=\"w\"\ngroup=\"g\"\nsource=\"x\"\n"
            @test length(load_band_table(bad(ok))) == 1
            @test_throws ArgumentError load_band_table(bad(replace(ok, "[100,200]" => "[200,100]")))
            @test_throws ArgumentError load_band_table(bad(replace(ok, "source=\"x\"" => "source=\"nope\"")))
            @test_throws ArgumentError load_band_table(bad(replace(ok, "ir=\"s\"" => "ir=\"strong\"")))
            @test_throws ArgumentError load_band_table(bad(ok * "partners=[\"missing\"]\n"))
            @test_throws ArgumentError load_band_table(bad(ok * "dispersion=50\n"))
            # A lab file overrides and extends the bundled table
            lab = load_band_table(bad(replace(ok, "id=\"a\"" => "id=\"co_ketone\"")); base=t)
            @test length(lab) == length(t)
            @test lab["co_ketone"].range == (100.0, 200.0)
            lab2 = load_band_table(bad(ok); base=t)
            @test length(lab2) == length(t) + 1
        end
    end

    @testset "Position score" begin
        s = OpticalSpectroscopy._position_score
        @test s(1715.0, 1.0, (1705.0, 1725.0), 10.0) == 1.0
        @test s(1735.0, 0.0, (1705.0, 1725.0), 10.0) ≈ exp(-0.5)
        @test s(1700.0, 0.0, (1705.0, 1725.0), 10.0) > s(1690.0, 0.0, (1705.0, 1725.0), 10.0)
    end

    ids(a, i) = [s.entry.id for s in a.suggestions[i]]
    tier(a, i, id) = only(s.tier for s in a.suggestions[i] if s.entry.id == id)

    @testset "Carboxylic acid in IR needs its partner bands for Likely" begin
        # Broad O–H near 3000, C=O near 1705, C–O near 1290
        a = suggest_bands([1290.0, 1705.0, 3000.0], [30.0, 25.0, 400.0], [0.7, 1.0, 0.6]; technique=:ir)
        @test tier(a, 2, "co_acid") == :likely
        @test tier(a, 3, "oh_acid") == :likely
        @test tier(a, 1, "co_acid_co") == :likely
        # Without the O–H the C=O is only Possible
        c = suggest_bands([1290.0, 1705.0], [30.0, 25.0], [0.7, 1.0]; technique=:ir)
        @test all(s -> s.tier == :possible, c.suggestions[2])
        # The C=O alone is only Possible
        b = suggest_bands([1705.0], [25.0], [1.0]; technique=:ir)
        @test tier(b, 1, "co_acid") == :possible
        @test all(s -> s.tier == :possible, b.suggestions[1])
    end

    @testset "Ambiguity is kept" begin
        # 1735 sits at the ester/aldehyde boundary: both stay candidates
        a = suggest_bands([1735.0], [20.0], [1.0]; technique=:ir)
        @test "co_ester" in ids(a, 1) && "co_aldehyde" in ids(a, 1)
        @test length(a.suggestions[1]) <= 3
    end

    @testset "Diagnostic bands" begin
        a = suggest_bands([2230.0], [12.0], [1.0]; technique=:raman)
        @test first(a.suggestions[1]).entry.id == "cn_nitrile"
        @test first(a.suggestions[1]).tier == :likely
        # Atmospheric CO2 is flagged as background
        b = suggest_bands([2349.0], [20.0], [1.0]; technique=:ir)
        @test first(b.suggestions[1]).entry.background
        # CO2 is Raman-inactive in this table: never suggested in Raman
        c = suggest_bands([2349.0], [20.0], [1.0]; technique=:raman)
        @test !("co2_stretch" in ids(c, 1))
        # Silicon substrate line in Raman
        d = suggest_bands([520.7], [4.0], [1.0]; technique=:raman)
        @test first(d.suggestions[1]).entry.id == "si_phonon"
        @test first(d.suggestions[1]).tier == :likely
    end

    @testset "Selection rules and strength" begin
        # Strong IR peak at an internal-alkyne position: band is very weak in IR
        a = suggest_bands([2200.0], [10.0], [1.0]; technique=:ir)
        if "cc_triple_internal" in ids(a, 1)
            @test tier(a, 1, "cc_triple_internal") == :possible
        end
        # Acid dimer C=O asymmetric stretch is IR-only; Raman gets the in-phase band
        r = suggest_bands([1650.0], [15.0], [1.0]; technique=:raman)
        @test !("co_acid" in ids(r, 1))
        @test "co_acid_raman" in ids(r, 1)
    end

    @testset "Shape" begin
        # A sharp 10 cm⁻¹ peak at 3000 is not the very broad acid O–H
        a = suggest_bands([3000.0, 1705.0], [10.0, 20.0], [0.5, 1.0]; technique=:ir)
        @test !("oh_acid" in ids(a, 1)) || tier(a, 1, "oh_acid") == :possible
    end

    @testset "Fingerprint region needs a partner" begin
        # A lone peak at 1100 cm⁻¹ gets no suggestion from non-diagnostic bands
        a = suggest_bands([1100.0], [20.0], [1.0]; technique=:ir)
        @test all(s -> s.entry.diagnostic, a.suggestions[1])
        # With the H-bonded O–H present, the alcohol C–O appears, but only as
        # Possible: O–H and N–H overlap, and 1000–1260 cm⁻¹ is crowded.
        b = suggest_bands([1100.0, 3330.0], [20.0, 250.0], [1.0, 0.8]; technique=:ir)
        @test "co_alcohol" in ids(b, 1)
        @test tier(b, 1, "co_alcohol") == :possible
        @test tier(b, 2, "oh_hbond") == :possible
    end

    @testset "Competing groups" begin
        # Alkyl C–H stretches and bends: Likely together
        a = suggest_bands([1375.0, 1460.0, 2870.0, 2960.0], [10.0, 15.0, 15.0, 20.0], [0.3, 0.5, 0.6, 1.0]; technique=:ir)
        @test tier(a, 4, "ch_sp3_as") == :likely
        @test tier(a, 2, "ch2_bend") == :likely
        # One peak cannot stand in for two partner bands: a single peak at 3350
        # fits both NH₂ stretches, so with the 1610 bend the amine has two of
        # its three bands at most, on different peaks.
        b = suggest_bands([1610.0, 3350.0], [15.0, 20.0], [0.5, 1.0]; technique=:ir)
        @test length(only(s for s in b.suggestions[2] if s.entry.id == "nh_amine").partners_found) <= 1
        # Bands that overlap common ones are never Likely (nitro, sulfone, carboxylate)
        c = suggest_bands([1350.0, 1550.0], [15.0, 15.0], [1.0, 0.9]; technique=:ir)
        @test all(s -> s.tier == :possible, vcat(c.suggestions...))
        # Several peaks in one band's range: only the prominent ones are Likely
        d = suggest_bands([1375.0, 1460.0, 2870.0, 2930.0, 2960.0], [10.0, 15.0, 15.0, 15.0, 20.0],
                          [0.3, 0.5, 0.6, 0.1, 1.0]; technique=:ir)
        @test tier(d, 4, "ch_sp3_as") == :possible
        @test tier(d, 5, "ch_sp3_as") == :likely
    end

    @testset "Dispersive Raman bands" begin
        # D band at 1350 cm⁻¹ with a 514.5 nm laser; at 785 nm (1.58 eV) it is ~1310
        a = suggest_bands([1350.0, 1580.0, 2700.0], [40.0, 20.0, 35.0], [0.5, 1.0, 0.8];
                          technique=:raman, laser_nm=514.5)
        @test tier(a, 1, "carbon_d") == :likely
        b = suggest_bands([1310.0, 1580.0, 2620.0], [40.0, 20.0, 35.0], [0.5, 1.0, 0.8];
                          technique=:raman, laser_nm=785.0)
        @test "carbon_d" in ids(b, 1)
        # Unknown laser: dispersive bands are never Likely
        c = suggest_bands([1350.0, 1580.0, 2700.0], [40.0, 20.0, 35.0], [0.5, 1.0, 0.8]; technique=:raman)
        @test tier(c, 1, "carbon_d") == :possible
    end

    @testset "Cavity fringes withhold suggestions" begin
        x = collect(1600.0:40.0:1880.0)                 # 8 evenly spaced fringes
        a = suggest_bands(x, fill(8.0, length(x)), ones(length(x)); technique=:ir)
        @test all(isempty, a.suggestions)
        @test occursin("cavity", a.note)
        @test looks_like_fringes(x)
        @test !looks_like_fringes([1000.0, 1450.0, 1710.0, 2900.0, 3300.0])
        b = suggest_bands(x, fill(8.0, length(x)), ones(length(x)); technique=:ir, check_fringes=false)
        @test any(!isempty, b.suggestions)
    end

    @testset "PeakInfo method and edge cases" begin
        x = collect(1600.0:0.5:1800.0)
        y = @. exp(-((x - 1715) / 6)^2)
        pk = find_peaks(x, y)
        a = suggest_bands(pk; technique=:ir)
        @test length(a.suggestions) == length(pk)
        @test "co_ketone" in ids(a, 1)
        @test suggest_bands(Float64[], Float64[], Float64[]; technique=:ir).suggestions == Vector{BandSuggestion}[]
        @test_throws ArgumentError suggest_bands([1.0], [1.0], [1.0]; technique=:uvvis)
        @test_throws ArgumentError suggest_bands([1.0, 2.0], [1.0], [1.0]; technique=:ir)
    end
end

@testset "find_peaks: flat-topped (saturated) peaks" begin
    x = collect(1600.0:1.0:1800.0)
    y = @. min(exp(-((x - 1715) / 10)^2), 0.6)    # clipped at 0.6: a plateau
    y .+= @. 0.3 * exp(-((x - 1650) / 5)^2)
    pk = find_peaks(x, y)
    pos = [p.position for p in pk]
    @test any(p -> abs(p - 1715) <= 1, pos)
    @test any(p -> abs(p - 1650) <= 1, pos)
end

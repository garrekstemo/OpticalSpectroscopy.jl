"""
Band assignment suggestions for FTIR and Raman peaks.

Matches peak positions against a table of characteristic vibrational bands
(`data/bands.toml`) and returns ranked candidates in two tiers, `:likely`
and `:possible`. The score is a ranking heuristic, not a probability.
Suggestions are hypotheses for a person to accept or reject.
"""

# =============================================================================
# Types
# =============================================================================

const _STRENGTHS = Dict("vs" => 5, "s" => 4, "m" => 3, "w" => 2, "vw" => 1, "inactive" => 0)
const _SHAPES = ("line", "sharp", "broad", "very_broad")

"""
    BandEntry

One characteristic band from the band table. Positions are in cm⁻¹.

# Fields
- `id`, `mode`, `name` — key, short label (e.g. `"ν(C=O)"`), plain-words name
- `range::Tuple{Float64,Float64}` — characteristic range in cm⁻¹
- `ir`, `raman::Int` — expected strength, 0 (inactive) to 5 (very strong)
- `shape::Symbol` — `:line` (gas-phase rotational lines), `:sharp`, `:broad` or `:very_broad`
- `group::String` — functional group or material
- `partners::Vector{String}` — ids of bands of the same group that should also appear
- `diagnostic::Bool` — strong evidence on its own
- `background::Bool` — atmosphere or instrument, not the sample
- `can_be_likely::Bool` — false for bands whose positions overlap common bands
  so often that position alone cannot support them (always `:possible`)
- `dispersion::Float64` — Raman shift change per eV of laser energy (cm⁻¹/eV)
- `laser_nm::Float64` — laser wavelength `range` applies to (NaN if not dispersive)
- `source::String` — citation key, resolved through `BandTable.sources`
- `ref::String` — where in the source (table or section)
- `checked::Bool` — whether the range has been checked against its source
- `note::String` — known shifts and overlaps
"""
struct BandEntry
    id::String
    mode::String
    name::String
    range::Tuple{Float64,Float64}
    ir::Int
    raman::Int
    shape::Symbol
    group::String
    partners::Vector{String}
    diagnostic::Bool
    background::Bool
    can_be_likely::Bool
    dispersion::Float64
    laser_nm::Float64
    source::String
    ref::String
    checked::Bool
    note::String
end

Base.show(io::IO, e::BandEntry) =
    print(io, "BandEntry(", e.id, ", ", e.mode, ", ", Int(e.range[1]), "–", Int(e.range[2]), " cm⁻¹)")

"""
    BandTable

A set of [`BandEntry`](@ref) values with their citations. Load one with
[`load_band_table`](@ref); [`default_band_table`](@ref) is the bundled table.
"""
struct BandTable
    entries::Vector{BandEntry}
    sources::Dict{String,String}
    index::Dict{String,Int}
end

BandTable(entries::Vector{BandEntry}, sources::Dict{String,String}) =
    BandTable(entries, sources, Dict(e.id => i for (i, e) in enumerate(entries)))

Base.length(t::BandTable) = length(t.entries)
Base.getindex(t::BandTable, id::AbstractString) = t.entries[t.index[id]]
Base.haskey(t::BandTable, id::AbstractString) = haskey(t.index, id)
Base.show(io::IO, t::BandTable) = print(io, "BandTable(", length(t.entries), " bands)")

"""
    BandSuggestion

A candidate assignment for one peak.

# Fields
- `peak::Int` — index of the peak in the input
- `entry::BandEntry` — the matched band
- `tier::Symbol` — `:likely` or `:possible`
- `score::Float64` — ranking score in (0, 1]; not a probability
- `partners_found`, `partners_missing::Vector{String}` — ids of partner bands
- `evidence::Vector{String}` — short reasons, for display
"""
struct BandSuggestion
    peak::Int
    entry::BandEntry
    tier::Symbol
    score::Float64
    partners_found::Vector{String}
    partners_missing::Vector{String}
    evidence::Vector{String}
end

Base.show(io::IO, s::BandSuggestion) =
    print(io, "BandSuggestion(peak ", s.peak, ", ", s.entry.mode, " ", s.entry.group, ", ", s.tier, ")")

"""
    BandAssignment

Result of [`suggest_bands`](@ref): `suggestions[i]` holds up to `max_candidates`
candidates for peak `i`, best first. `note` is non-empty when suggestions were
withheld, for example for a spectrum that looks like cavity fringes.
"""
struct BandAssignment
    suggestions::Vector{Vector{BandSuggestion}}
    note::String
end

# =============================================================================
# Loading
# =============================================================================

const _DEFAULT_TABLE_PATH = joinpath(@__DIR__, "..", "data", "bands.toml")
const _DEFAULT_TABLE = Ref{Union{Nothing,BandTable}}(nothing)

"""
    default_band_table() -> BandTable

The band table bundled with the package (`data/bands.toml`), loaded once.
"""
function default_band_table()
    t = _DEFAULT_TABLE[]
    if t === nothing
        t = load_band_table(_DEFAULT_TABLE_PATH)
        _DEFAULT_TABLE[] = t
    end
    return t
end

"""
    load_band_table(path; base=nothing) -> BandTable

Read a band table from a TOML file (format in `data/bands.toml`). With `base`,
the file's entries are added to `base`, and an entry whose `id` is already in
`base` replaces it. Throws `ArgumentError` for a malformed entry.
"""
function load_band_table(path::AbstractString; base::Union{Nothing,BandTable}=nothing)
    raw = TOML.parsefile(path)
    sources = Dict{String,String}(string(k) => string(v) for (k, v) in get(raw, "sources", Dict()))
    entries = BandEntry[_parse_band(b, path) for b in get(raw, "band", Any[])]
    if base !== nothing
        merged = copy(base.entries)
        pos = copy(base.index)
        for e in entries
            if haskey(pos, e.id)
                merged[pos[e.id]] = e
            else
                push!(merged, e)
                pos[e.id] = length(merged)
            end
        end
        entries = merged
        sources = merge(base.sources, sources)
    end
    table = BandTable(entries, sources)
    _validate_table(table, path)
    return table
end

function _parse_band(b::AbstractDict, path)
    id = string(get(b, "id", ""))
    isempty(id) && throw(ArgumentError("$path: a band has no id"))
    req(k) = haskey(b, k) ? b[k] : throw(ArgumentError("$path: band $id has no `$k`"))
    r = req("range")
    (r isa AbstractVector && length(r) == 2) || throw(ArgumentError("$path: band $id: range must be [low, high]"))
    lo, hi = Float64(r[1]), Float64(r[2])
    lo <= hi || throw(ArgumentError("$path: band $id: range low $lo > high $hi"))
    lo > 0 || throw(ArgumentError("$path: band $id: range must be positive cm⁻¹"))
    strength(k) = begin
        v = string(req(k))
        haskey(_STRENGTHS, v) || throw(ArgumentError("$path: band $id: $k = \"$v\" is not one of $(join(keys(_STRENGTHS), ", "))"))
        _STRENGTHS[v]
    end
    shape = string(get(b, "shape", "sharp"))
    shape in _SHAPES || throw(ArgumentError("$path: band $id: shape \"$shape\" is not one of $(join(_SHAPES, ", "))"))
    dispersion = Float64(get(b, "dispersion", 0.0))
    laser = Float64(get(b, "laser_nm", NaN))
    dispersion != 0 && !(laser > 0) &&
        throw(ArgumentError("$path: band $id: a dispersive band needs laser_nm"))
    source = string(req("source"))
    isempty(source) && throw(ArgumentError("$path: band $id has an empty source"))
    BandEntry(id, string(req("mode")), string(req("name")), (lo, hi),
        strength("ir"), strength("raman"), Symbol(shape), string(req("group")),
        String[string(p) for p in get(b, "partners", String[])],
        Bool(get(b, "diagnostic", false)), Bool(get(b, "background", false)),
        Bool(get(b, "can_be_likely", true)),
        dispersion, laser, source, string(get(b, "ref", "")), Bool(get(b, "checked", false)), string(get(b, "note", "")))
end

function _validate_table(t::BandTable, path)
    length(t.index) == length(t.entries) || throw(ArgumentError("$path: duplicate band ids"))
    for e in t.entries
        haskey(t.sources, e.source) ||
            throw(ArgumentError("$path: band $(e.id) cites unknown source \"$(e.source)\""))
        for p in e.partners
            haskey(t.index, p) || throw(ArgumentError("$path: band $(e.id) names unknown partner \"$p\""))
            p == e.id && throw(ArgumentError("$path: band $(e.id) names itself as a partner"))
        end
    end
    return nothing
end

# =============================================================================
# Matching
# =============================================================================

const _HC_EV_NM = 1239.841984  # h c in eV·nm

"""
    looks_like_fringes(positions; min_peaks=5, max_cv=0.15) -> Bool

True when the peaks are close to evenly spaced, as Fabry–Pérot fringes are.
`max_cv` is the largest coefficient of variation of the spacings.
"""
function looks_like_fringes(positions::AbstractVector{<:Real}; min_peaks::Int=5, max_cv::Real=0.15)
    length(positions) < min_peaks && return false
    d = diff(sort(collect(Float64, positions)))
    m = mean(d)
    m > 0 || return false
    return std(d) / m <= max_cv
end

"""
    suggest_bands(positions, widths, prominences; technique, kwargs...) -> BandAssignment
    suggest_bands(peaks::Vector{PeakInfo}; technique, kwargs...) -> BandAssignment

Suggest vibrational assignments for peaks at `positions` (cm⁻¹, as Raman shift
for Raman), with full widths `widths` (cm⁻¹; 0 if unknown) and `prominences`
(any consistent unit; only ratios are used).

A candidate is `:likely` when the peak lies within the band's range (or within
σ of it), the band is at least medium strength in this technique, the peak's
relative strength and width do not contradict the band, and the band is
diagnostic or most of its partner bands are also among the peaks (more found
than missing), with no strong partner missing unless two or more were found. When two groups are equally supported for a peak, neither is
`:likely`; when several peaks fit one band, only those at least half as
prominent as the strongest of them are. Other
candidates that score at least `min_score` are `:possible`. Below 1500 cm⁻¹ a
non-diagnostic band is only suggested when a partner is present.

# Keywords
- `technique` — `:ir` or `:raman` (required)
- `sigma` — position uncertainty per peak, cm⁻¹ (default: a quarter of the width)
- `table` — the [`BandTable`](@ref) (default: [`default_band_table`](@ref))
- `tol` — extra tolerance for shifts outside a range, cm⁻¹ (default 10)
- `laser_nm` — Raman excitation wavelength, for dispersive bands such as D and 2D
- `max_candidates` — candidates kept per peak (default 3)
- `min_score` — smallest score kept (default 0.3)
- `check_fringes` — withhold suggestions when the peaks look like cavity fringes (default true)
"""
function suggest_bands(positions::AbstractVector{<:Real}, widths::AbstractVector{<:Real},
                       prominences::AbstractVector{<:Real};
                       technique::Symbol,
                       sigma::Union{Nothing,AbstractVector{<:Real}}=nothing,
                       table::BandTable=default_band_table(),
                       tol::Real=10.0,
                       laser_nm::Union{Nothing,Real}=nothing,
                       max_candidates::Int=3,
                       min_score::Real=0.3,
                       check_fringes::Bool=true)
    technique in (:ir, :raman) || throw(ArgumentError("technique must be :ir or :raman, got :$technique"))
    n = length(positions)
    (length(widths) == n && length(prominences) == n) ||
        throw(ArgumentError("positions, widths and prominences must have the same length"))
    sigma !== nothing && length(sigma) != n &&
        throw(ArgumentError("sigma must have one value per peak"))
    empty = [BandSuggestion[] for _ in 1:n]
    n == 0 && return BandAssignment(empty, "")
    if check_fringes && looks_like_fringes(positions)
        return BandAssignment(empty,
            "The peaks are evenly spaced, like cavity fringes, so no band assignments are suggested.")
    end

    x = collect(Float64, positions)
    w = collect(Float64, widths)
    σ = sigma === nothing ? w ./ 4 : collect(Float64, sigma)
    pmax = maximum(abs, prominences)
    rel = pmax > 0 ? abs.(collect(Float64, prominences)) ./ pmax : ones(n)

    # Position score of every peak against every band, and whether the peak
    # fits the band cleanly (close to its range, strength and width agree).
    nb = length(table.entries)
    ranges = [_shifted_range(e, laser_nm) for e in table.entries]
    expected = [technique === :ir ? e.ir : e.raman for e in table.entries]
    pos = [_position_score(x[i], σ[i], ranges[j], tol) for i in 1:n, j in 1:nb]
    # A weak peak still counts as a partner (a strong band can be weak next to
    # a stronger one); a strong peak does not fit a band expected to be weak.
    fits = [expected[j] > 0 && pos[i, j] >= 0.8 &&
            !(expected[j] <= 2 && rel[i] > 0.6) &&
            _shape_factor(table.entries[j].shape, w[i], nothing) == 1 for i in 1:n, j in 1:nb]

    # Three passes. The first finds each peak's best-supported group; later
    # passes count a partner band only on a peak that has no better
    # explanation of its own, so one peak cannot vouch for two unrelated groups.
    winner = fill("", n)
    claimed = fill("", n)      # a group Likely elsewhere that this peak also fits
    out = Vector{Vector{BandSuggestion}}(undef, n)
    for pass in 1:3
        newwinner = fill("", n)
        for i in 1:n
            cands = BandSuggestion[]
            support = Int[]
            eligible = Bool[]
            for (j, e) in enumerate(table.entries)
                expected[j] == 0 && continue
                sp = pos[i, j]
                sp < min_score && continue
                evidence = String[]
                lo, hi = ranges[j]
                push!(evidence, lo <= x[i] <= hi ?
                    "Inside $(round(Int, lo))–$(round(Int, hi)) cm⁻¹" :
                    "Outside $(round(Int, lo))–$(round(Int, hi)) cm⁻¹ by $(round(Int, min(abs(x[i] - lo), abs(x[i] - hi)))) cm⁻¹")
                ss = _strength_factor(expected[j], rel[i], technique, evidence)
                sh = _shape_factor(e.shape, w[i], evidence)
                found, missing = _partners(table, e, i, fits, expected, winner, claimed)
                isempty(found) || push!(evidence, "Partner bands found: " * join((table[p].mode for p in found), ", "))
                isempty(missing) || push!(evidence, "Partner bands missing: " * join((table[p].mode for p in missing), ", "))
                # Crowded fingerprint region: a lone non-diagnostic band says little.
                x[i] < 1500 && !e.diagnostic && isempty(found) && continue
                dispersive_unknown = e.dispersion != 0 && laser_nm === nothing
                dispersive_unknown && push!(evidence, "Laser wavelength unknown; this band moves with it")
                score = sp * ss * sh
                score < min_score && continue
                d = x[i] < lo ? lo - x[i] : (x[i] > hi ? x[i] - hi : 0.0)
                ok = e.can_be_likely && d <= σ[i] && expected[j] >= 3 && ss == 1 && sh == 1 && !dispersive_unknown &&
                     (e.diagnostic || (!isempty(found) &&
                                       (length(found) > length(missing) || isempty(missing)) &&
                                       (length(found) >= 2 || !any(p -> expected[table.index[p]] >= 4, missing))))
                push!(cands, BandSuggestion(i, e, :possible, score, found, missing, evidence))
                push!(support, 1 + length(found) + e.diagnostic)
                push!(eligible, ok)
            end
            # Likely: the eligible group with the most support, if it is the only one.
            best = maximum((support[k] for k in eachindex(cands) if eligible[k]); init=0)
            groups = unique(cands[k].entry.group for k in eachindex(cands) if eligible[k] && support[k] == best)
            if length(groups) == 1
                newwinner[i] = only(groups)
                for k in eachindex(cands)
                    if eligible[k] && support[k] == best
                        c = cands[k]
                        cands[k] = BandSuggestion(c.peak, c.entry, :likely, c.score, c.partners_found,
                                                  c.partners_missing, c.evidence)
                    end
                end
            elseif length(groups) > 1
                for k in eachindex(cands)
                    eligible[k] && support[k] == best &&
                        push!(cands[k].evidence, "Equally supported by another group; ambiguous")
                end
            end
            order = sortperm(eachindex(cands); by = k -> (cands[k].tier === :likely ? 0 : 1, -support[k], -cands[k].score))
            out[i] = cands[order[1:min(max_candidates, length(order))]]
        end
        winner = newwinner
        confirmed_now = Set(g for g in winner if g != "")
        for k in 1:n
            winner[k] == "" || (claimed[k] = winner[k]; continue)
            j = findfirst(j -> fits[k, j] && table.entries[j].group in confirmed_now, 1:nb)
            claimed[k] = j === nothing ? "" : table.entries[j].group
        end
    end
    # A Likely label is withheld when the peak also fits a band of another
    # group that is Likely elsewhere in the spectrum: that group explains it
    # equally well.
    confirmed = Set(winner[k] for k in 1:n if winner[k] != "")
    for (i, cands) in enumerate(out)
        out[i] = map(cands) do c
            c.tier === :likely || return c
            rival = findfirst(j -> table.entries[j].group != c.entry.group &&
                                   table.entries[j].group in confirmed &&
                                   any(k -> k != i && winner[k] == table.entries[j].group, 1:n) &&
                                   fits[i, j], 1:nb)
            rival === nothing && return c
            r = table.entries[rival]
            BandSuggestion(c.peak, c.entry, :possible, c.score, c.partners_found, c.partners_missing,
                           vcat(c.evidence, "Also fits $(r.mode) of $(r.group), found elsewhere in this spectrum"))
        end
    end
    # A band's Likely label goes to its most prominent peaks only.
    strongest = Dict{String,Float64}()
    for cands in out, c in cands
        c.tier === :likely || continue
        strongest[c.entry.id] = max(get(strongest, c.entry.id, 0.0), rel[c.peak])
    end
    for (i, cands) in enumerate(out)
        out[i] = [c.tier === :likely && rel[i] < 0.5 * get(strongest, c.entry.id, 0.0) ?
                  BandSuggestion(c.peak, c.entry, :possible, c.score, c.partners_found, c.partners_missing,
                                 vcat(c.evidence, "A stronger peak fits this band better")) : c
                  for c in cands]
        sort!(out[i]; by = c -> c.tier === :likely ? 0 : 1)
    end
    return BandAssignment(out, "")
end

function suggest_bands(peaks::AbstractVector{PeakInfo}; kwargs...)
    suggest_bands([p.position for p in peaks], [p.width for p in peaks],
                  [p.prominence for p in peaks]; kwargs...)
end

# Range for the given laser, for dispersive Raman bands.
function _shifted_range(e::BandEntry, laser_nm)
    (e.dispersion == 0 || laser_nm === nothing) && return e.range
    Δ = e.dispersion * (_HC_EV_NM / laser_nm - _HC_EV_NM / e.laser_nm)
    return (e.range[1] + Δ, e.range[2] + Δ)
end

function _position_score(x, σ, (lo, hi), tol)
    lo <= x <= hi && return 1.0
    d = x < lo ? lo - x : x - hi
    return exp(-d^2 / (2 * (σ^2 + tol^2)))
end

# Marks a candidate down when the peak's relative strength contradicts the
# band's expected strength for this technique.
# Relative strengths below 0.15 (very strong bands) or 0.08 (strong bands)
# of the largest peak count as weak.
function _strength_factor(expected, rel, technique, evidence)
    tech = technique === :ir ? "IR" : "Raman"
    if expected <= 2 && rel > 0.6
        _note!(evidence, "Strong peak, but this band is weak in $tech")
        return 0.5
    elseif expected == 3 && rel > 0.9
        _note!(evidence, "Strongest peak, but this band is only medium in $tech")
        return 0.8
    elseif (expected == 5 && rel < 0.15) || (expected == 4 && rel < 0.08)
        _note!(evidence, "Weak peak, but this band is strong in $tech")
        return 0.7
    end
    return 1.0
end

_note!(evidence::Vector{String}, s) = push!(evidence, s)
_note!(::Nothing, s) = nothing

# Marks a candidate down when the peak width contradicts the band's shape.
# Widths are full widths in cm⁻¹; 0 means unknown.
function _shape_factor(shape, w, evidence)
    w > 0 || return 1.0
    if shape === :line && w > 10
        _note!(evidence, "Peak is $(round(Int, w)) cm⁻¹ wide; gas-phase lines are narrower")
        return 0.3
    elseif shape === :very_broad && w < 60
        _note!(evidence, "Peak is $(round(Int, w)) cm⁻¹ wide; this band is very broad")
        return 0.4
    elseif shape === :broad && w < 25
        _note!(evidence, "Peak is $(round(Int, w)) cm⁻¹ wide; this band is broad")
        return 0.5
    elseif shape === :sharp && w > 120
        _note!(evidence, "Peak is $(round(Int, w)) cm⁻¹ wide; this band is sharp")
        return 0.6
    end
    return 1.0
end

# A partner band is found when another peak fits it (close to its range, with
# a width that fits and not too strong for a weak band), on a peak of its own, and, after the first pass, that peak is not
# better explained by a different group. A missing partner counts against
# the group only when it is expected at medium strength or above.
function _partners(table, e, i, fits, expected, winner, claimed)
    found = String[]
    missing = String[]
    used = Set(i)              # each partner on a different peak
    for p in e.partners
        j = table.index[p]
        expected[j] == 0 && continue
        k = findfirst(k -> k ∉ used && fits[k, j] && (claimed[k] == "" || claimed[k] == e.group), axes(fits, 1))
        hit = k !== nothing
        hit && push!(used, k)
        if hit
            push!(found, p)
        elseif expected[j] >= 3       # a weak band may simply not show
            push!(missing, p)
        end
    end
    return found, missing
end

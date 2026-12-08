# Band Assignment

`suggest_bands` proposes vibrational assignments for FTIR and Raman peaks by
matching their positions against a table of characteristic group frequencies.
Suggestions are hypotheses: each comes in one of two tiers, `:likely` or
`:possible`, with the evidence behind it. The score orders candidates; it is
not a probability.

```julia
x, y = ...                      # an FTIR absorbance spectrum in cm⁻¹
peaks = find_peaks(x, y)
a = suggest_bands(peaks; technique = :ir)
for (p, cands) in zip(peaks, a.suggestions)
    isempty(cands) && continue
    c = first(cands)
    println(round(p.position), " cm⁻¹  ", c.entry.mode, "  ", c.entry.name, "  (", c.tier, ")")
end
```

## How candidates are ranked

For a peak at x̃ with uncertainty σ and a band with range [a, b], the position
score is 1 inside the range and falls off outside it as
exp(−d² / 2(σ² + τ²)), where d is the distance to the nearer edge and τ the
tolerance (`tol`, default 10 cm⁻¹). The score is multiplied down when the
peak's relative strength contradicts the band's expected IR or Raman strength,
and when its width contradicts the band's shape (sharp, broad, very broad).

A candidate is `:likely` only when the peak is in range (or within σ), its
strength and width agree, and the band is diagnostic on its own or its partner
bands are among the other peaks. Below 1500 cm⁻¹, a non-diagnostic band is
suggested only when a partner is present. Peaks that are evenly spaced, as
Fabry–Pérot fringes are, get no suggestions unless `check_fringes = false`.

## The band table

The bundled table is `data/bands.toml`. Each entry cites its source and, for
Larkin (2018), the table it was checked against. A lab can add or override
entries with its own file:

```julia
lab = load_band_table("lab_bands.toml"; base = default_band_table())
suggest_bands(peaks; technique = :raman, table = lab)
```

## API

```@docs
suggest_bands
BandAssignment
BandSuggestion
BandEntry
BandTable
load_band_table
default_band_table
looks_like_fringes
```

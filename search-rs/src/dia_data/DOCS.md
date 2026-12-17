# Problem

In data-independent acquisition (DIA), spectra are acquired in repeating cycles of isolation
windows. The raw layout is spectrum-centric: the peaks of one spectrum lie contiguously in memory.
Peptide-centric analysis needs the opposite — every observation of one m/z across all cycles —
which in the raw layout is scattered over millions of spectra.

`DIAData` holds a transposed representation. Per isolation window, peaks are grouped by m/z bin and
ordered by cycle, so an extracted ion chromatogram is one contiguous slice:

```text
spectrum-centric (alpharaw)              m/z-centric (DIAData)

spectrum 122 ▸ 512.3  687.4              m/z 512.3 ▸ cycle 40  cycle 41
spectrum 125 ▸ 512.3  903.5              m/z 687.4 ▸ cycle 40  cycle 42
spectrum 128 ▸ 687.4                     m/z 903.5 ▸ cycle 41

one row = one scan                       one row = one chromatogram
```

# Terminology

| Field | Meaning |
|---|---|
| `spectrum_idx` | Position in the flat, global list of spectra. |
| MS2 signature | The isolation window of each MS2 spectrum, in acquisition order. MS1 spectra (isolation window `[-1, -1]`) are not part of it. |
| pattern | The shortest sequence of MS2 isolation windows that repeats exactly. Standard DIA: one sweep. 4 alternating schemes of 100 windows: 400 windows (`pattern_len`), 4 cycles (`cycles_per_pattern`). |
| cycle | One sweep of the isolation windows across the m/z range. A pattern holds one or more cycles. |
| `cycle_idx` | The cycle of an MS2 spectrum, counted from 0 over the run (`dia_cycle::detect_dia_cycle`). |
| padding | MS2 spectra outside the region where the pattern repeats, and the incomplete cycle at its start. They are dropped. |
| observation | All MS2 spectra of one distinct isolation window. For standard DIA this is one scan position of the cycle. A window measured twice per cycle is one observation with two spectra per cycle. |
| `mz_index` | Bin in the global `MZIndex`, a 1 ppm grid spanning 150 to 2000 m/z (2_590_781 bins). |

# Data Transformation

## Input: alpharaw spectra (spectrum-centric)

An acquisition with one MS1 survey scan and two MS2 windows per cycle. The excerpt below is taken
from mid-run, cycles 40 to 42:

```text
         cycle 40                     cycle 41                     cycle 42
 ┌─────┬─────────┬─────────┐  ┌─────┬─────────┬─────────┐  ┌─────┬─────────┬─────────┐
 │ MS1 │[400,425[│[425,450[│  │ MS1 │[400,425[│[425,450[│  │ MS1 │[400,425[│[425,450[│
 └─────┴─────────┴─────────┘  └─────┴─────────┴─────────┘  └─────┴─────────┴─────────┘
    Δ=0     Δ=1       Δ=2        Δ=0     Δ=1       Δ=2        Δ=0     Δ=1       Δ=2
   #120   #121      #122        #123   #124      #125        #126   #127      #128
                       ▲                            ▲                            ▲
                       └───────── tracked: same window, once per cycle ──────────┘
```

```text
spectrum_idx |           scan          |      cycle_idx     | isolation_window
-------------|-------------------------|--------------------|-----------------
     120     |            0            |         40         |  (MS1 survey)
     121     |            1            |         40         |    [400, 425[
     122     |            2            |         40         |    [425, 450[
     123     |            0            |         41         |  (MS1 survey)
     124     |            1            |         41         |    [400, 425[
     125     |            2            |         41         |    [425, 450[
     126     |            0            |         42         |  (MS1 survey)
     127     |            1            |         42         |    [400, 425[
     128     |            2            |         42         |    [425, 450[
```

The rest of this example follows `scan == 2`, the `[425, 450[` window. That pick
is arbitrary: every MS2 window is built the same way, and all of them are built in parallel. The
window is visited once per cycle, so its three spectra are 122, 125 and 128, three spectra apart.

Peaks of those three spectra (referenced via `peak_start_idx` / `peak_stop_idx`).
These are fragment m/z, so they are unrelated to the precursor isolation window and generally fall
outside it:

```text
Spectrum 122 (cycle 40):     Spectrum 125 (cycle 41):     Spectrum 128 (cycle 42):
  peak_mz=512.3, int=12_450    peak_mz=512.3, int=18_820    peak_mz=687.4, int=9_130
  peak_mz=687.4, int=31_775    peak_mz=903.5, int=4_260
```

## Step 1: Detect the cycle and group by isolation window into PackedObservation

`DIAData::from_alpharaw` detects the cycle from the MS2 signature of the whole run
(`dia_cycle::detect_dia_cycle`), which gives the `cycle_idx` of each MS2 spectrum and marks the
padding. `DIAData::from_cycle` drops the padding and makes one observation per distinct isolation
window, in order of first appearance. Each spectrum of a window adds its peaks at its `cycle_idx`;
`num_cycles` is the number of cycles of the run for every observation. `observation_positions` keeps
the offset of the window's first spectrum in its cycle over the number of MS2 spectra of that cycle.
The MS1 survey scans (isolation window `[-1, -1]`) are not an MS2 window and go to `Ms1Data`
instead, see [MS1 survey scans](#ms1-survey-scans). The `[425, 450[` window is observation 1, with
`observation_positions[1] == 0.5`:

```text
quadrupole_observations[1] = PackedObservation {
    isolation_window: [425.0, 450.0],
    num_cycles: 3,
    ...
}
```

## Step 2: Map peak_mz to mz_index via MZIndex::find_closest_index

Each m/z is mapped to the closest bin of the global 1 ppm grid:

```text
MZIndex::find_closest_index(512.3) -> mz_index 1_228_745
MZIndex::find_closest_index(687.4) -> mz_index 1_522_472
MZIndex::find_closest_index(903.5) -> mz_index 1_795_957
```

## Step 3: Pack the peaks sorted by (mz_index, k)

Each spectrum of the observation gets an index `k` in acquisition order, and `spectrum_cycle_idx[k]`
holds its cycle (ascending). In the example, the spectra 122, 125 and 128 are `k = 0, 1, 2` of
the cycles 40, 41 and 42. Peaks are sorted by `mz_index`, then by `k`, with a stable counting sort,
so peaks of one spectrum in one bin keep their input order. Each peak becomes one `u32` word, the low
6 bits of its `mz_index` in bits 31–26 and `k` in bits 25–0, and one `u16` log intensity code:

```text
position | mz_index  | mz_index & 63 | k | word            | intensity (code)
---------|-----------|---------------|---|-----------------|-----------------
    0    | 1_228_745 |       9       | 0 |  9 << 26 | 0    |   12_450
    1    | 1_228_745 |       9       | 1 |  9 << 26 | 1    |   18_820
    2    | 1_522_472 |      40       | 0 | 40 << 26 | 0    |   31_775
    3    | 1_522_472 |      40       | 2 | 40 << 26 | 2    |    9_130
    4    | 1_795_957 |      53       | 1 | 53 << 26 | 1    |    4_260
```

The intensity code is 0 for intensity 0 and `1 + round(ln(max(i, 1)) / ln(1e10) × 65_534)` otherwise,
decoded through a table of 65_536 `f32`: steps of 0.035 %, at most 0.018 % error from 1 to 1e10.

## Step 4: Create the block index

The block of a peak, `mz_index >> 6`, is not in the word. `block_starts[b]` is the first word of
block `b`, and `block_starts[b + 1]` its end, one entry per 64 bins (40_481 blocks and the end):

```text
block  | mz_index range      | block_starts[b] | block_starts[b + 1]
-------|---------------------|-----------------|--------------------
19_199 | 1_228_736..1_228_800 |        0        |          2
23_788 | 1_522_432..1_522_496 |        2        |          4
28_061 | 1_795_904..1_795_968 |        4        |          5
```

A peak costs 6 bytes; the block index costs 162 KB per observation.

# MS1 survey scans

The MS1 scans keep their own time axis in `DIAData::ms1` (`Ms1Data`), so they do not need to follow
the MS2 cycle. All MS1 scans form one `PackedObservation` built as in steps 2 to 4, with the
peaks indexed by MS1 scan instead of by cycle, and `rt_values` holds the retention time of each
scan. In the example, the scans 120, 123 and 126 become MS1 scans 0, 1 and 2.

alphaDIA passes all spectra of a run in acquisition order, MS1 and MS2 scans mixed, padding
included (`DIAData::from_alpharaw`). The MS1 scans are found by their isolation window [-1, -1], and
the cycle is detected from the MS2 scans only. Thus the MS1 spacing does not need to fit the MS2
cycle. An MS1 scan every 14 scans with 20 MS2 windows gives the same cycle as an MS1 scan every 21
scans.

The RT of a cycle is the RT of its first MS2 spectrum (`RTIndex`). The MS1 scans of a candidate are
those acquired from the start of its first cycle up to the start of the cycle after its last
(`Ms1Data::scan_range`), and each scan belongs to the last cycle that starts at or before it. After
the last cycle, the RT index ends at the first padding MS2 spectrum, so the MS1 scans of trailing
padding are never read.

# Query Example

To fill the XIC of m/z 512.3 ± tolerance over the cycles `[40, 42)`:

```text
mz_range_indices(...)            -> mz_index 1_228_745..=1_228_745, block 19_199
block_starts[19_199..19_201]     -> words 0..2
spectrum_cycle_idx partitions    -> spectra k in [0, 2) are the cycles [40, 42)
words 0 and 1: bin 9, k 0 and 1  -> dense_xic[0] += 12_450, dense_xic[1] += 18_820
```

A short run of words (at most 48) is read in one loop without branches; a long run is searched per
`mz_index` for `mz_index & 63 << 26 | k0`. Peaks are added in the order (`mz_index`, `k`), so the float
sums are those of a layout sorted by m/z bin and cycle.

# Ion mobility filter

Callers pick observations with `DIADataTrait::select_observations(precursor_mz, mobility)`. Each
selected observation comes with a `ScanFilter`, the associated type of `QuadrupoleObservationTrait`,
which `fill_xic_slice`, `fill_xic_and_mz_slice` and `closest_peak_in_cycle` apply while reading
peaks.

- `DIAData` has no ion mobility dimension. Its `ScanFilter` is `()`, the mobility is ignored and the
  selected observations are exactly those of `DIAData::get_valid_observations`.
- Data with an ion mobility dimension (timsTOF) can use the filter to keep only peaks whose scan lies
  within `mobility ± tolerance` and isolated the precursor.

`MobilityFilter` is either `Any` (no restriction) or `Window { mobility, tolerance }`. Build it from a
library mobility with `MobilityFilter::from_library(mobility, tolerance)`: a NaN mobility (the library
has none) or an infinite tolerance gives `Any`, and a NaN or negative tolerance, or a mobility that
is not finite and positive, is an error.

Selection, scoring and quantification all take the filter from
`precursor.mobility_filter(mobility_tolerance)`, built from the library ion mobility, the precursor
column `mobility_library` of the flat library.

# Benefits

- Memory and allocation optimized storage of sparse arrays instead of list of structs
- O(1) slice lookup with contiguous memory reads, replacing scattered access across spectra

# Constraints

- Requires building transposed structure once upfront
- Upper limit of resolution needs to be known upfront
- The MS2 DIA cycle needs to be consistent across all MS2 spectra; the MS1 scans do not need to follow it

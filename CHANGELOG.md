# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.11](https://github.com/OxideAV/oxideav-openexr/compare/v0.0.10...v0.0.11) - 2027-01-02

### Added

- read rectangular OpenEXR regions without decoding unrelated chunks
- index flat OpenEXR files and decode individual mipmap or ripmap levels

### Other

- share flat chunk decoding and borrow native OpenEXR payloads

## [0.0.10](https://github.com/OxideAV/oxideav-openexr/compare/v0.0.9...v0.0.10) - 2026-12-27

### Other

- Require oxideav-core 0.3

## [0.0.9](https://github.com/OxideAV/oxideav-openexr/compare/v0.0.8...v0.0.9) - 2026-12-13

### Other

- Repair rustdoc links and mark literal notation as code
- exact in-place coefficient quantiser; tolerances once per chunk
- header requirement verdicts of the multi-part note
- Multi-level tiled reader under the worker budget; second black-box header reader in the layout tests
- two-queue code-length construction, burst decode, adaptive lookup width
- Chunk-parallel decode and encode under a worker budget; serial colour-view packing and tile building tightened
- tiled output off the origin; encode_all writes every single-part layout per part
- Multi-part layout per the observer note: typed layout rules, table-driven readers, byte-level repack; deep tile sample order
- info / ExrPart: layers and multiView views exposed
- row-at-a-time vertical passes, direct interior windows; framework-path fixture test; bench
- luminance/chroma closed loop through reference tools
- Luminance/chroma (Y / RY / BY) decode + encode on the traced model; multiView naming rules
- API hygiene: #[non_exhaustive] on growable enums + image / part / header records, with constructors

### Added

- `layout` module — the multi-part file layout from the staged observer note, standalone (no framework dependency): `FileLayout::read` / `read_headers` (version flags, header list, per-part kind, chunk counts computed from the part geometry, table positions), `FileLayout::chunks` (every chunk located through the offset tables, part numbers checked, zeroed tables rebuilt from the chunks), `check_layout(bytes, strict)`, `chunk_count(kind, attributes)`, `PartKind`, `PartLayout`, `ChunkMap`.
- `LayoutViolation` + `ExrError::Layout`: typed layout errors naming the rule and the part — format version, unassigned or conflicting version flags, a header list without its empty header, a part without `name` / `type`, an unknown `type`, a tiled part without `tiles`, `displayWindow` / `pixelAspectRatio` / `chromaticities` not agreeing with part 0, offset tables or chunks out of bounds, a wrong part number on a chunk, a header its chunks cannot back. `is_tolerated()` marks the irregularities conforming readers read through (missing / wrong `chunkCount`, zeroed tables, duplicate part names, an unannounced long name, a deep flag that does not match the parts): collected in `FileLayout::irregularities`, errors under `DecodeOptions::strict` / `check_layout(.., true)`.
- Byte-level repack: `split_parts` / `split_parts_with(&SplitOptions)` (every part of a multi-part file as a single-part file; optionally without the multi-part-only attributes) and `combine_parts` / `combine_parts_with(&CombineOptions)` (single-part files of any kind — flat scanline, flat tiled, deep scanline, deep tiled — into one multi-part file; shared attributes and unique names checked, or reconciled on request). The staged single-part and multi-part fixtures are reproduced byte for byte in both directions.
- Tests against the staged multi-part fixtures (`tests/fixtures/multipart/`, 37 files): layout facts, every part decoded to the SHA-1 pixel hash its producer reported, the eleven rejected files failing with their rule, the eleven tolerated files decoding to the unmodified pixels; and a property test over writer-built files mixing every part type (strict layout, formula chunk counts, split / combine identity, reordered chunks, zeroed tables, black-box readers reading headers and pixels).
- `layout` fuzz target (layout check, split, combine, the readers behind them; raw, table-overlay and header-patch modes).
- Chunk-parallel reading and writing under a worker budget: `DecodeOptions::threads` / `EncodeOptions::threads` (`with_threads`), `with_threads(n, || ..)` for the depth API, and `set_execution_context` on the registry decoder / encoder. Covers `parse_exr`, `parse_exr_tiled_multilevel`, the scanline and tile writers (one level, mip-map, rip-map) and through them `decode*` / `encode` / `encode_all`. Serial by default; decoded samples, written bytes and errors are identical at every budget (`tests/thread_budget.rs`). On a 2 Mpx RGBA image, serial → 8 workers: ZIP decode 30 → 198 Mpx/s, PIZ 41 → 265, DWAA 44 → 229, B44 119 → 474, NONE 179 → 784; ZIP encode 7 → 44, PIZ 41 → 168, DWAA 21 → 95 (README table; `examples/throughput.rs`).
- `encode` writes tiled files (ONE_LEVEL / MIPMAP / RIPMAP) with the data and display windows off the origin; `encode_all` writes each frame as `encode` would — tiles, levels, storage order, luminance/chroma, per-frame data windows — and combines the results (it was scanline / INCREASING_Y at the origin only). Black-box readers read headers and pixels of every variant.
- Luminance/chroma (`Y` / `RY` / `BY`) decode reproducing the reference RGBA interface bit-exactly: luminance weights solved from `chromaticities` in binary64 and rounded to binary32, the separable 27-tap chroma reconstruction filter (`reconstruct_chroma_2x2`, `RECONSTRUCTION_TAPS`; horizontal first, binary16 between passes, edge replication), the ratio conversion, and the diagonal-neighbour saturation limiter. Nine traced fixtures (`tests/fixtures/ryby/`) decode bit-exactly, 11 776 / 11 776 samples.
- Black-box closed loop through reference tools (`tests/luma_chroma_reference_loop.rs`, skip-if-absent): the reference's decode + re-write of our luminance/chroma files reproduces our `encode(decode(..))` luminance plane bit-for-bit (2×2 … 40×30, smooth and noisy) and every plane for constant-chroma images; a reference read + re-write of our files keeps every stored plane bit-identical across NONE … B44A.
- Luminance/chroma encode matching the reference writer: binary16 `Y`, per-pixel binary16 ratios, separable 27-tap decimation (`decimate_chroma_2x2`, `DECIMATION_TAPS`), 7-bit `Y` / 5-bit ratio mantissa rounding (`round_half_mantissa`, `Y_MANTISSA_BITS`, `CHROMA_MANTISSA_BITS`); the traced writer fixture's stored planes reproduced 384 / 384. `EncodeOptions::luma_chroma_rounding` / `with_luma_chroma_rounding` (registry option `luma_chroma_rounding`) and `rgb_to_luma_chroma_with` turn the mantissa rounding off.
- `channel_view` / `default_view`: per-channel `multiView` classification (the view is the last prefix component when listed).
- `ImageInfo::layers` / `ImageInfo::views` (header-only: every decodable layer name with its shape and view, and the `multiView` list), `ExrPart::views` / `ExrPart::channel_view`.
- `LayerKind::PartialRgb`: one or two of `R` / `G` / `B`, decoded with the missing components as `0`.
- `new(..)` (every field, in declaration order) on every newly `#[non_exhaustive]` record listed below, so callers keep a way to build them.

### Fixed

- Deep tiled parts: the sample data of a tile is stored scanline by scanline (each channel contiguous within a scanline), as the staged deep-tiled fixture shows — the readers and writers treated it as one run per channel over the whole tile, so reference-written deep tiles more than one row high decoded with scrambled channels, and such tiles written here were unreadable elsewhere. All seven deep-tile readers and writers now use the stored order.
- Deep tiles: an uncompressed sample-count table padded to the full tile size keeps its valid entries first, in order — an edge tile narrower than the tile width was read with the wrong row stride.
- Multi-part readers locate chunks through the offset tables instead of walking the file in storage order: chunks stored in any order, interleaved between parts or after a gap now decode, and a chunk carrying another part's number is refused instead of being credited to that part.
- `chunkCount` is no longer trusted: offset tables are sized from the part geometry (a missing or wrong attribute decodes; a hostile count sizes nothing).
- Attribute and channel names up to 255 bytes are read whether or not the long-name flag is set, and every writer sets the flag (`0x400`) when a name exceeds 31 bytes (it was never set outside the container muxer, so such files were unreadable by this crate and irregular for others).
- `encode_all` / the multi-part writers no longer emit files a conforming reader refuses: parts disagreeing on `pixelAspectRatio` or carrying `chromaticities` that part 0 lacks are `ExrError::Layout(SharedAttributeMismatch)`.
- Header-sized allocations in the depth readers (`parse_exr`, `parse_exr_tiled_multilevel`, the multi-part readers) are refused when the chunks cannot back them (`PixelDataNotBacked`), and unchecked tile-coordinate products in the multi-level readers no longer overflow.
- `info` / the single-part deep readers no longer copy the whole file to read a deep header.

### Changed

- Every reader validates the version field: format version other than 2, an unassigned flag bit, or the single-part-tiled flag next to the deep or multi-part flag is `ExrError::Layout`.
- Multi-part readers refuse what conforming readers refuse (a part without `name`, shared attributes that disagree, `tiles` on a scanline part).
- Duplicate part names in the multi-part writers are `ExrError::Layout(DuplicatePartName)` (was `InvalidData`).
- `decode_with` on a multi-part file decodes only the selected part (it decoded every part and kept one); `decode_all` reads each flat part through the single-part reader.
- Tile writers build payloads from row slices (type dispatch outside the sample loop) and the colour view is filled in place: serial NONE decode 179 → 267 Mpx/s (FLOAT 318 → 574).
- Huffman container (PIZ, DWA AC stream): code lengths from a two-queue merge instead of a priority queue — the same lengths, so the same bytes (pinned against the previous construction) — and a decoder that resolves several table codes per refill, with a 16-bit lookup table on large chunks with long codes (same results at every table width, pinned). PIZ FLOAT encode 9 → 18 Mpx/s, PIZ HALF decode 41 → 55 Mpx/s serial.
- DWA encoder: the coefficient quantiser evaluates its candidates in place (exact in binary32) instead of converting each back from binary16, and per-coefficient tolerances are computed once per chunk — the same output for every input (pinned against the previous form over every half value and 2 M random inputs). DWAA encode 21 → 23 Mpx/s serial, 95 → 114 at 8 workers.
- A part without `displayWindow` is read with the data window standing in: the multi-part note observes a file with the attribute removed from every part being accepted (the rule is agreement between parts, not presence).
- A multi-part file whose deep flag does not match its parts is read (strict mode reports it).
- The container muxer / demuxer repack through `layout` (same bytes for regular files; `name` / `type` / `chunkCount` are inserted in byte-wise name order when the header is sorted).
- The colour view follows the reference channel-presence rules: luminance channels win over `R` / `G` / `B`; `Y` + `RY` (or `BY`) alone decodes with the missing ratio `0`; `RY` / `BY` without `Y` decode with `Y = 0.5`; a partial RGB triple decodes with zeros. `LayerKind` classification follows the same rules.
- `rgb_to_luma_chroma` / `luma_chroma_to_rgb` and the `LumaChroma` encode / decode paths use the traced filters, rounding and saturation limiting instead of the earlier bilinear / tent approximation (still used for sampling factors other than 1×1 / 2×2), and the BT.709 weights are now the exact chromaticities-derived binary32 values.
- `find_layer` / `DecodeOptions::layer`: with a `multiView` header the default view's name always selects the un-prefixed set (a literal `<default>.*` layer is ignored); layer views come from the last prefix component only (`right.spec` is in no view).
- `encode` refuses sub-sampled chroma over a data window whose origin is not a multiple of the sampling factor.
- `#[non_exhaustive]` on the growable enums `LayerKind`, `MultipartMixedPart`, `MultipartMixedImage`, `Compression`, `AttributeValue`. `PixelType` (uint / half / float), `LineOrder` and `EnvMap` stay exhaustive: the file format fixes their value sets.
- `#[non_exhaustive]` on the records `TiledLevel`, `MultilevelTiledImage`, `MultilevelTiledPart`, `DeepExrImage`, `DeepScanlinePart`, `DeepScanlineInput`, `MultipartDeepScanlinePart`, `DeepTiledInput`, `DeepTiledImage`, `MultipartDeepTiledPart`, `DeepTiledPart`, `DeepMipmapTiledLevelInput`, `DeepMipmapTiledInput`, `DeepTiledMipmapLevel`, `DeepMipmapTiledImage`, `DeepRipmapTiledLevelInput`, `DeepRipmapTiledInput`, `DeepTiledRipmapCell`, `DeepRipmapTiledImage`, `MultipartDeepMipmapTiledPart`, `DeepMipmapTiledPart`, `MultipartDeepRipmapTiledPart`, `DeepRipmapTiledPart`, `VersionField`, `ParsedHeader`, `ExrLayer`, `ChromaPlane`, `RgbPlanes`, `LumaChromaPlanes`, `MipmapLevel`, `RipmapPyramid`, `MultipartScanlinePart`, `MultipartMipmapTiledPart`, `MultipartRipmapTiledPart`, `MultipartTiledPart`, `ExrPlane`, `ExrPart`, `Channel`, `Preview`, `Attribute`. The plain value types `Box2i`, `Box2f`, `Chromaticities`, `Timecode`, `Keycode` and `TileDesc` stay as they are.

## [0.0.8](https://github.com/OxideAV/oxideav-openexr/compare/v0.0.7...v0.0.8) - 2026-10-23

### Fixed

- last two constant-size chunks_exact sites (piz, dwa) on as_chunks

### Other

- edition 2024, MSRV 1.95

### Changed

- edition 2024, MSRV 1.95

## [0.0.7](https://github.com/OxideAV/oxideav-openexr/compare/v0.0.6...v0.0.7) - 2026-10-05

### Added

- image-crate API contract — probe/info/decode/encode root vocabulary, ExrImage colour view, DecodeOptions/EncodeOptions, registry as thin adapter
- registry decoder part_name option — select a multi-part part by its name attribute
- registry encoder part-shape options — tiled ONE_LEVEL / MIPMAP / RIPMAP + line orders
- layered / multi-view channel names — typed layer enumeration + registry layer option
- registry encoder colour=luma_chroma — RGB(A) frames written as Y RY BY (+A) with sub-sampled chroma
- luminance/chroma (Y RY BY) colour reconstruction on the framework decode path

### Fixed

- f32_to_half rounds (2^-25, 2^-24) up to the smallest subnormal half

### Other

- one stream per distinct part layout (gateway follow-up)
- lockfile + seed corpus for the demux target
- the openexr demuxer + muxer behind register_containers (Layer 2)
- README examples use the current registry API
- fuzz + ci + docs: contract_api fuzz target, standalone clippy job, README in the contract's section order
- zlib through compcol (zlib feature only) instead of flate2
- branch-light f32_to_half + hoisted DWA inverse LUT — DWA decode +69..94%
- fold the round-457 parse_flat session corpus growth
- decode_chunk target — compressed-chunk decoders in isolation (PIZ / DWA / B44 / PXR24 / ZIP / RLE)
- recycled zlib states, fused ZIP unpredict pass, register-resident Huffman reader with direct long-code matching
- hide internal pub surface from rustdoc/semver (fleet rule 2026-09-01)

### Added

- **The `openexr` container** (`container` module, `registry` feature): `register` / `register_containers` now install a probe (magic → 100, `.exr` hint → 25), a demuxer and a muxer besides the `.exr` extension, so the framework (`oxideav_image::open`, the CLI) can open and write `.exr` files through the registry. The demuxer declares one video stream per distinct (geometry, native layout, colour signal) among the viewable parts, in first-appearance order — `RgbaF32Le` / `RgbF32Le` / `GrayF32Le` as `info` reports for that part, so a grey part next to an RGB one is never mislabelled; packets carry their stream index and the muxer accepts several video streams; a single-part file is one packet, a multi-part file one packet per viewable part in file order — each a valid single-part file repacked byte for byte (header, recomputed offset table, chunks minus the part-number prefix; payloads untouched), deep / viewless parts skipped like `decode_all`; `pts` = part index in a `1/1` time base, no `duration` (parts are not timed); `metadata()` carries `comment` / `owner` / `date` and the part names. The muxer writes one packet verbatim and combines several single-part packets into a multi-part file (inverse repack; `name` / `type` / `chunkCount` derived, the shared `displayWindow` = union of the packets' windows as `encode_all` does — the reference reader refuses parts that disagree on it). Pinned: registry planes == Layer 1 planes across 3 layouts × 10 compressions × FLOAT / HALF × scanline / tiled (120 cases), multi-part files (incl. mixed scanline / tiled / MIPMAP / AOV-only / deep), `demux(mux(frames)) == frames`, hostile inputs, and an independent reader (`exrinfo`, opaque process) opening the combined file and every repacked packet; new `demux` fuzz target (60 s / 339 k runs clean)

### Changed

- **Image-crate API contract (`IMAGE_CRATE_API`).** The crate root now speaks the contract vocabulary: `probe`, `info -> ImageInfo`, `decode` / `decode_with(&DecodeOptions) -> ExrImage`, `decode_rgb8` / `decode_rgba8`, `decode_all` / `decode_all_with -> Vec<Frame>` (one per part), `decode_from`, `encode(&ExrImage, &EncodeOptions)`, `encode_rgb8` / `encode_rgba8`, `encode_to`, `encode_all(&[Frame], ..)`; types `ExrImage { width, height, format, planes, color, metadata, data_window, display_window, attributes }`, `Plane`, `ColorInfo` / `ColorRange`, `Metadata`, `RgbImage` / `RgbaImage`, `ImageInfo`, `Frame`, `ExrPixelFormat` (= `PixelFormat`: `GrayF32Le` / `RgbF32Le` / `RgbaF32Le`), `DecodeOptions` (limits enforced before allocation, `strict`, `part` / `part_name` / `layer`), `EncodeOptions` (pixel type, compression, colour layout, chroma sampling, layer, tile size, levels, line order, window overrides, `input_gamma`), `ExrError` (= `Error`; new `LimitExceeded` and `Io(std::io::Error)` variants, `#[non_exhaustive]`, no longer `Clone` / `PartialEq`)
- **`ExrImage` changed meaning.** The pre-contract `ExrImage` (every channel as a named `f32` plane) is now `ExrPart`; `parse_exr` and the multi-part readers return it unchanged otherwise. The contract `ExrImage` is the part's colour view — `R G B (A)`, `Y (A)` or `Y RY BY (A)` reconstructed to RGB — as one packed little-endian `f32` plane (HALF widened exactly, FLOAT bit-for-bit, UINT converted; no clamp, no tone mapping); `to_rgb8` / `to_rgba8` clamp to `[0, 1]` × 255
- The registry `Decoder` / `Encoder` are thin adapters over `decode_with` / `encode` (one implementation); the decoder frame now carries the colour-signal side-channel (OpenEXR defines its colour semantics: linear light, `chromaticities` or the BT.709 default), and the encoder additionally accepts `Rgb24` / `Rgba` frames by the raw-path rule (`b / 255`, `input_gamma` option); `make_decoder` / `make_encoder` are public, `register_registries` added; the frame bridge is `From<ExrImage> for VideoFrame`, `ExrImage::from_video_frame`, `TryFrom<(&VideoFrame, &CodecParameters)>`
- `ColorInfo` derives H.273 primaries code points from the `chromaticities` attribute (BT.709 1, BT.470 M 4, BT.470 B/G 5, BT.601-525 6, film 8, BT.2020 9, XYZ 10, P3 DCI 11, P3 D65 12, EBU 3213 22; else 2 with the raw chromaticities on `ExrImage::chromaticities()`), linear transfer 8, matrix 0, full range; a part without the attribute reports BT.709 (the format's documented default)
- The scanline writer honours the `dataWindow` origin in chunk coordinates (`y_min + i × blockHeight`; unchanged for windows at the origin); the tiled ONE_LEVEL / MIPMAP / RIPMAP and multi-part writers can carry extra non-structural header attributes
- `Cargo.toml` excludes `/tests` and `/fuzz` from the published package
- zlib (ZIP / ZIPS / PXR24 chunks, deep ZIPS blocks) now goes through `compcol` (the workspace compression crate, zlib feature only) instead of `flate2`; the per-thread reused encoder / bounded decoder are kept. compcol's deflate emits different but valid bytes (a 64×48 RGBA float sample: ZIP 47 962 → 47 997 bytes, PXR24 27 678 → 27 676, ZIPS identical) — no test pinned the compressed bytes, every pin is on decoded pixels and still holds, and files written before this change decode identically. Deep ZIPS blocks are now inflated through the same size-bounded path as flat chunks

- fuzz: new `contract_api` target drives `probe` / `info` / `decode` / `decode_with` (limits, strict, part / layer) / `decode_rgb8` / `decode_rgba8` / `decode_all` raw and over writer-built scanline / luma-chroma / tiled multi-level / multi-part bases across every compression scheme (first session: 729k runs, 1 117-file corpus folded, no findings); the `ci-standalone` job now also runs clippy with `--no-default-features`
- README reordered to the contract (Standalone use, Framework use, Supported layouts, Options, Metadata and colour, Limits, format specifics)

### Deprecated

- `encode_exr_scanline_rgba_float`, `encode_exr_scanline_rgba_float_with`, `encode_exr_scanline_rgba_float_with_line_order`, `encode_exr_tiled_rgba_float_with`, `encode_exr_tiled_rgba_float_with_line_order`, `encode_exr_tiled_rgba_float_mipmap_box_filter`, `encode_exr_tiled_rgba_float_ripmap_box_filter`, `encode_exr_multipart_rgba_float_with` → `encode` / `encode_all` with `EncodeOptions` (one release as wrappers)
- `registry::ExrDecoderOptions` → `DecodeOptions`, `registry::ExrEncoderOptions` → `EncodeOptions` (type aliases); `ColourLayout` / `LevelMode` now live at the crate root

### Added

- luminance/chroma colour reconstruction: new `luma_chroma` module (chromaticities-derived luminance weights, `Y RY BY` ↔ RGB, bilinear chroma reconstruction + tent reduction); the registry decoder now maps `Y` + `RY` + `BY` (+ `A`) parts to `RgbF32Le` / `RgbaF32Le`, validated against a reference EXR tool as an opaque process
- registry encoder `colour=luma_chroma` option (+ `chroma_sampling`): RGB(A) frames written as `Y RY BY` (+ `A`) with 2×2 (or any) chroma sub-sampling; accepted by the reference tools and cross-checked against the RGB path
- layered channel names: new `layers` module (`enumerate_layers` / `ExrImage::layers` — typed layer enumeration with colour shape and multi-view tagging); registry decoder `layer` option selects a prefixed layer or the default view, encoder `layer` option prefixes the written channels; validated against reference-produced multi-view files
- registry encoder part-shape options: `tile_size` (tiled ONE_LEVEL), `levels` (`mipmap` / `ripmap`, box-filtered from the frame) and `line_order` (`decreasing_y`, tiled `random_y`) across every compression scheme
- registry decoder `part_name` option: select a multi-part part by its `name` attribute (multi-part stereo `left` / `right`), overriding `part`

### Fixed

- `f32_to_half` flushed every value in (2^-25, 2^-24) to zero; IEEE 754 round-to-nearest-even (and a reference EXR tool's FLOAT→HALF conversion) rounds them up to the smallest subnormal half. Affects HALF encodes of such tiny magnitudes only

### Changed

- perf: per-thread recycled zlib inflater/deflater, fused ZIP unpredict + de-interleave pass, register-resident Huffman bit reader with direct long-code matching and flat per-length tables, sparse PIZ LUT build — ZIPS decode +39%, ZIP +28%, RLE +15–37%, PIZ +13–28%, ZIPS encode +24%, PIZ encode +17% (byte-identical output; see BENCHMARKS.md)
- perf: branch-light `f32_to_half` (pinned bit-exact to the original over 16.7M patterns + boundary sweeps) and the DWA inverse-LUT hoisted out of the texel loop — DWAA decode +83% HALF, DWAB +94%, HALF encode +8–9% across schemes

## [0.0.6](https://github.com/OxideAV/oxideav-openexr/compare/v0.0.5...v0.0.6) - 2026-08-30

### Added

- DWAA/DWAB across tiled, multilevel, multi-part and mixed flat paths; fix no-default-features cfg slip
- DWAA/DWAB decode + encode for scanline images (staged observer-spec §3 + tables)
- PIZ across tiled, multilevel, multi-part and mixed flat paths
- PIZ decode + encode for scanline images (staged observer-spec §2)
- lossy PXR24/B44/B44A for single-part multilevel writers; fix: PXR24 raw-fallback conformance
- multilevel (MIPMAP/RIPMAP) lineOrder write support
- tiled DECREASING_Y + RANDOM_Y write support (canonical-keyed offset table)
- DECREASING_Y scanline write + lineOrder conformance (observer-derived)

### Fixed

- reject over-subscribed Huffman code-length tables
- cap the Huffman decoder output reservation
- bound the zlib inflate reservation against hostile declared sizes
- deep-scanline multi-part readers misordered sample lists for non-canonical chunk storage
- extend file-global displayWindow fix to the four deep multipart writers
- multi-part displayWindow must be file-global (unequal-sized parts were unreadable)

### Other

- framework round trips through the registry for the float family
- describe the true-HDR framework path, retire the pending-core prose
- emit and accept the core 0.1.35 scene-referred float family
- fold deep-tile late-init pairs into tuple bindings for clippy 1.98
- record the round-450 DWA-path fuzz findings in the README
- fold the round-450 session corpus growth
- memoize the writer-built overlay bases
- reference-produced HTJ2K files must be rejected cleanly
- lossy flat parts + a flat tiled part in the parse_multipart_mixed overlay base
- sub-sampled-chroma and mixed-classification base shapes in the parse_flat overlay spread
- fold the round-446 parse_flat session corpus growth in
- refresh BENCHMARKS.md with the round-446 PIZ/DWA numbers; CHANGELOG + README notes
- 64-bit Huffman bit writer, interior-block gather fast path, hoisted DWA write-back dispatch
- buffered Huffman bit reader, monomorphized wavelet steps, sparse DWA block fill + DC-only IDCT
- collision-proof temp paths — pid + per-process sequence joins the timestamp
- cite the staged GAP-TRACKER inventory for the inverse-CSC constants without naming a reference source file
- DWA depth coverage — legacy v0 chunk decode, pLinear semantics, sub-sampled lossy channels
- PIZ + DWAA/DWAB rows in the codec matrix and BENCHMARKS.md
- PIZ/DWA in the parse_flat overlay spread; README + module prose reflect the completed compression matrix
- refresh the stale round-4 followups note (lossy coverage + lineOrder landed)
- lineOrder capability row, multilevel lossy + PXR24 fallback notes, parse_flat fuzz target
- parse_flat target for scanline/tiled/multilevel + lossy decoders; clean bounded sessions
- independent-reader cross-validation via exrinfo (OpenEXRCore) + exr2aces chromaticities
- add CI / crates.io / docs.rs / MIT-license badges

### Changed

- **Framework integration is now true HDR** on the `oxideav-core`
  0.1.35 scene-referred float family. The registry decoder emits
  `RgbaF32Le` / `RgbF32Le` / `GrayF32Le` frames (IEEE binary32 LE,
  linear light, no clamp and no tone-map: HALF widened exactly, FLOAT
  bit-for-bit, UINT converted) in place of the `Rgba64Le`
  clamp-to-unit preview, choosing the format from the part's channel
  set — `R G B A` → RGBA, `R G B` → RGB, `Y` → gray, `Y A` → RGBA with
  `Y` replicated; any other set (partial triples, `RY`/`BY`, `Z`-only,
  AOV-only), sub-sampled colour channels and deep parts are
  `Unsupported`. A new `part` decoder option selects the part of a
  multi-part file (flat scanline / tiled, or level 0 of a multi-level
  tiled part). The registry encoder accepts the same three formats,
  writes `A B G R` / `B G R` / `Y` scanline channels, and gains
  `pixel_type` (`float` default / `half`) and `compression` (all ten
  scanline codes) options; the advertised capability set is the float
  trio. `Rgba64Le` input is no longer accepted by the encoder.
  Registry tests cover unclamped HDR excursions, every mapping rule
  and rejection, bit-exact FLOAT round trips across the five lossless
  codecs for all three formats, half-rounded HALF round trips, the
  five lossy codecs in both types, padded strides, deep rejection and
  multi-part part selection.

- Round-446 **PIZ / DWA performance pass** over the round-439
  first-cut entropy stages, bit-exact on both sides (the reference
  cross-validation suites pass unchanged; a new unit test pins the
  DC-only IDCT bitwise against the general butterfly across negative
  zero, infinity and NaN DC codes): the shared Huffman payload bit
  reader keeps a 64-bit left-aligned accumulator refilled seven bytes
  per unaligned load (replacing per-bit extraction), the bit writer
  flushes whole eight-byte accumulators, the PIZ wavelet drivers
  monomorphize over the step function so both variants inline into the
  innermost loop, DWA AC un-RLE writes non-zero coefficients straight
  through the inverse zig-zag into the raster block with a folded
  single-lane IDCT for DC-only blocks, the DWA encoder copies interior
  8×8 blocks row-wise, and the decoder hoists the channel-set dispatch
  out of the per-texel write-back. Measured (criterion matrix, Apple
  Silicon): PIZ scanline decode 203 → 270 MiB/s HALF / 237 → 353
  FLOAT, tiled decode +26–40%, PIZ encode +14–17%; DWAA/DWAB decode
  +9–14%, DWAB encode +8–12%. `BENCHMARKS.md` carries the full
  refreshed matrix. A bounded `parse_flat` fuzz session over the
  reworked decode arithmetic (93.8k runs, 5 min, address-sanitised)
  ran clean.

### Fixed

- **Out-of-bounds panic on over-subscribed Huffman code lengths** (a
  third fuzz finding on the DWA AC path). The static-Huffman decoder
  built its canonical codes from the wire-supplied code-length table
  without checking that the lengths form a valid prefix code. A table
  that over-subscribes the code space (Kraft sum above one) yields a
  code that does not fit in its bit length, which ran the fast
  decode-table fill past its end and panicked. The distribution is now
  validated — for every length the highest assigned code must still fit
  in that many bits — and an over-subscribed table is rejected with an
  error. A unit test builds such a table directly.
- **Unbounded Huffman-output reservation on hostile DWA chunks** (a
  second finding from the same address-sanitised fuzz session). The
  shared static-Huffman decoder reserved its output vector at the
  caller-declared symbol count, which for a DWA AC sub-stream is a
  header field read straight off the wire and only checked against the
  real block geometry *after* decoding. A chunk declaring billions of
  AC symbols reserved billions of `u16` before decoding a single one
  (out-of-memory). The reservation is now capped; the decode loop was
  already bounded by the coded-bit budget and its run-escape guard, so
  the buffer grows only to what the entropy data yields and a short
  stream terminates with an ordinary error. A unit test pins the bound.
- **Unbounded inflate reservation on hostile compressed chunks**
  (found by an address-sanitised `parse_flat` fuzz session over the
  DWA decode path). The shared zlib inflate helper reserved its output
  buffer at the caller-declared uncompressed size, and several of those
  sizes are read straight off the wire — a DWA chunk header's RLE /
  DC / AC counts among them — validated only *after* inflation. A chunk
  carrying a few bytes of deflate stream while declaring a multi-gigabyte
  inflated size therefore triggered a multi-gigabyte reservation before
  a single byte was produced (out-of-memory). The helper now caps its
  eager reservation and reads at most one byte past the exact size every
  caller requires, so memory stays proportional to the stream rather
  than to the claim; an over-producing stream is rejected with an
  ordinary error. Unit tests pin both bounds and the fuzz seed is kept
  in the corpus.
- Round-446 **temp-path collisions between parallel validation
  tests**: the suites named their scratch dirs/files with a wall-clock
  nanosecond stamp alone, and macOS SystemTime's microsecond
  granularity let two tests starting together share a directory and
  clobber each other's `.exr` files (observed as a spurious
  `mipmap_b44a_half` failure reading the sibling b44 test's file). All
  29 remaining test files now join the process id and a per-process
  sequence number to the stamp, matching the pattern the four
  `multipart_*` suites already used.

### Added

- Round-439 **PIZ compression — decode AND encode** for single-part
  scanline images (`Compression::Piz`, 32 scanlines per chunk), from
  the newly staged clean-room trace
  `docs/image/openexr/openexr-piz-dwa-observer-spec.md` §2. New
  `src/huf.rs` implements the shared static-Huffman payload container
  (canonical 58-bit-max codes rebuilt from transmitted lengths, 6-bit
  code-length alphabet with zero-run escapes per
  `tables/piz-huf-lengthcode-alphabet.csv`, run-length escape symbol at
  `iM`, 14-bit fast decode table); `src/piz.rs` implements the chunk
  framing (occupancy bitmap with the empty-bitmap `min > max` case),
  the chunk-derived range-compaction LUT, and both hierarchical 2D
  wavelet variants with the untransmitted `maxValue < 16384` selection
  rule. HALF / FLOAT / UINT channels (FLOAT and UINT as two interleaved
  16-bit components per sample) and sub-sampled channels are covered;
  the shared raw fallback (`compressed_len == uncompressed_len`)
  applies on both sides. Lossless and validated bit-exact both ways
  against a reference EXR binary invoked as an opaque process
  (`tests/piz_validation.rs`, auto-skips when the tool is absent):
  reference-encoded PIZ decodes bit-exact, and our PIZ encoding is
  accepted and decoded bit-exact by the reference.
- Round-439 **DWAA / DWAB compression — decode AND encode** for
  single-part scanline images (`Compression::Dwaa` 32 /
  `Compression::Dwab` 256 scanlines per chunk — the only wire
  difference), from the staged trace
  `docs/image/openexr/openexr-piz-dwa-observer-spec.md` §3 and the nine
  staged tables. `src/dwa.rs` implements the 88-byte eleven-slot chunk
  header, the version-2 channel-rule block (plus the staged legacy rule
  set for version-0/1 chunks), the four sub-streams (verbatim / AC /
  DC / RLE), (suffix, pixel-type) channel classification, BT.709 CSC
  triples, the binary32 perceptual half LUTs (computed at runtime from
  the staged closed form incl. the six documented binary32 patch
  entries), the 8×8 DCT with the staged truncated-π butterfly
  constants, plane-major DC + per-block-interleaved AC coding with the
  half-NaN zero-run escapes and end-of-block form, the ZIP byte
  preconditioning on DC, whole-region byte-plane split + byte RLE, and
  the shared raw fallback. Encoder emits version-2 chunks with
  static-Huffman AC, honours `dwaCompressionLevel` (default 45), and
  quantises with a set-bit-reducing search under the staged
  quantisation matrices. Stream orderings the spec leaves implicit were
  pinned by black-box observation of reference-produced chunks and are
  recorded in `tests/dwa_observer_notes.md` — including the
  wire-exactness finding that the IDCT DC pair folds `a·(c0 ± c4)`.
  Validation: reference-encoded DWAA/DWAB files (smooth, noisy, CSC
  triples, FLOAT, mixed schemes, multi-chunk DWAB) decode **bit-exactly
  equal** to the reference's own decode, and our encoded chunks are
  accepted and decoded bit-identically by the reference
  (`tests/dwa_decode_validation.rs`, `tests/dwa_encode_validation.rs`,
  auto-skip without the tool).
- Round-439 **`parse_flat` fuzz coverage for PIZ + DWAA/DWAB**: the
  overlay mode's shape × compression spread now includes all ten
  compression codes, reaching the PIZ bitmap / range-LUT / wavelet /
  canonical-Huffman and DWA rule-block / sub-stream / AC-run / IDCT
  decode arithmetic; a bounded local session (131k execs, 5 min,
  address-sanitised) ran clean.
- Round-439 **DWAA / DWAB across the full flat surface**: single-part
  tiled (ONE_LEVEL / MIPMAP / RIPMAP), multi-part scanline, multi-part
  tiled incl. the dedicated mipmap/ripmap writers, and mixed
  multi-part flat parts — decode and encode via the shared chunk codec
  (a tile is one chunk). With PIZ this closes the compression matrix:
  every flat writer/reader now accepts all ten compression codes (deep
  parts stay NONE / ZIPS / RLE by design). Round-trip tests across
  every surface plus reference cross-checks on the tiled path in both
  directions (`tests/dwa_tiled_multipart_validation.rs`). Also repairs
  a within-round `--no-default-features` breakage where the new `piz`
  module declaration had briefly captured the `registry` cfg gate.
- Round-439 **PIZ across the full flat surface**: single-part tiled
  (ONE_LEVEL / MIPMAP / RIPMAP), multi-part scanline, multi-part tiled
  (ONE_LEVEL and the dedicated MIPMAP / RIPMAP writers, which move from
  NONE/ZIP/ZIPS/RLE to NONE/ZIP/ZIPS/RLE/PIZ), and mixed multi-part
  flat parts — decode and encode, reusing the shared chunk codec (a
  tile is a self-contained chunk with origin row 0). Deep parts
  deliberately stay without PIZ (the spec text forbids it for deep
  data). Validated by bit-exact self round-trips through every reader
  plus reference-binary conversions in both directions for the tiled
  path (`tests/piz_tiled_multipart_validation.rs`).

- Round-410 **`lineOrder` conformance — DECREASING_Y scanline write
  support** (`encode_exr_scanline_rgba_float_with_line_order`, plus
  `encode_exr_scanline` now honours a caller-supplied `lineOrder`
  attribute). Wire facts derived by black-box observation of the
  reference reader binaries (see
  `tests/line_order_observer_notes.md`): the chunk offset table is
  ALWAYS keyed in canonical top-first order regardless of `lineOrder`
  (a table following the decreasing storage order is rejected with a
  chunk-leader error); `lineOrder` governs only the physical chunk
  storage order; RANDOM_Y is invalid for scanline images. The writer
  stores chunks bottom-first for DECREASING_Y and rejects RANDOM_Y on
  scanline output; the offset-table-driven reader already decoded any
  storage order and is now pinned by `tests/line_order_validation.rs`
  (wire-layout assertions + reference validation via `exrheader` echo,
  `exrinfo` acceptance, and `exrmetrics --convert` pixel-exact
  round-trip, auto-skipping when the tools are absent). Reader
  leniency for RANDOM_Y scanline headers (which reference readers
  refuse) is deliberate and pinned.
- Round-410 **tiled `lineOrder` write support — DECREASING_Y and
  RANDOM_Y** (`encode_exr_tiled_with_line_order` +
  `encode_exr_tiled_rgba_float_with_line_order`). Both non-default
  orders are valid for tiled files (observer-established; the scanline
  RANDOM_Y rejection does not apply). DECREASING_Y stores tile rows
  bottom-first (ty descending, tx ascending); RANDOM_Y emits a
  deterministic fixed-seed shuffle so output is reproducible; in every
  case the tile offset table stays keyed to the canonical
  ty-outer/tx-inner walk (entry `i` ↔ canonical tile `i`).
  Wire-layout, determinism, all-compression edge-tile round-trip, and
  reference validation (header echo + independent-reader acceptance +
  convert pixel-exact) tests added.
- Round-410 **multilevel `lineOrder` write support**
  (`encode_exr_tiled_mipmap_with_line_order` +
  `encode_exr_tiled_ripmap_with_line_order`). DECREASING_Y stores each
  level cell's tile rows bottom-first (canonical level walk kept);
  RANDOM_Y shuffles the whole chunk list deterministically; the tile
  offset table stays keyed to the canonical walk in every case. The
  shared multilevel chunk-emission tail is factored into
  `emit_tiled_chunks` / `multilevel_storage_order`. Tests pin
  full-pyramid / full-grid pixel-exact decode, canonical table keying
  per entry, byte-identical IncreasingY output, and reference
  validation of both non-default orders.
- Round-410 **lossy compression (PXR24 / B44 / B44A) for the
  single-part multilevel writers** (`encode_exr_tiled_mipmap` /
  `encode_exr_tiled_ripmap` and their line-order variants) — these
  previously accepted only NONE / ZIP / ZIPS / RLE while the ONE_LEVEL
  tiled and multi-part mixed writers already carried the lossy
  schemes. Tiles gather level-local f32 sub-planes and delegate to the
  shared ONE_LEVEL tile compressor. New
  `tests/multilevel_lossy_validation.rs` validates every scheme ×
  pyramid/grid shape by self round-trip within the scheme's
  quantisation tolerance plus reference cross-checks, including a
  **bit-exact reference-decode vs our-decode comparison** of the same
  file (both sides post-quantisation).
- Round-410 **`parse_flat` fuzz target** — the single-part flat decode
  entry points (`parse_exr` scanline + tiled ONE_LEVEL,
  `parse_exr_tiled_multilevel` MIPMAP / RIPMAP) had never been fuzzed,
  and they are the only route into the PXR24 byte-plane/delta and
  B44/B44A 4×4-block decoders. Raw mode plus an overlay mode that
  splices fuzz bytes over the offset-table + chunk region of
  writer-produced valid files across shape × compression × lineOrder
  combinations. Bounded sessions: `parse_flat` 1.34M runs / 7 min
  clean; regression runs of `parse_multipart_mixed` (705k / 3 min) and
  `parse_deep_scanline` (1.8M / 2 min) clean after the PXR24 fallback
  change. Corpora committed.

### Fixed

- Round-410 **deep-scanline multi-part readers misordered sample lists
  for non-canonical chunk storage** (`parse_exr_deep_multipart` and
  the mixed reader's `deepscanline` parts). Both walk chunks linearly
  (for robustness against zero-filled offset tables) and appended each
  chunk's variable-length samples in encounter order — a legal
  DECREASING_Y-stored file (chunks bottom-first, tables still
  canonically keyed) decoded with its per-channel sample lists in
  reversed block order while `samples_per_pixel` said otherwise
  (silent data corruption; flat parts scatter by row/tile and deep
  TILED parts buffer per-tile slabs, so only the deep SCANLINE
  accumulation was affected). Per-chunk sample lists are now buffered
  with their block row and stitched in canonical top-first order after
  the scan, and a new guard rejects chunks off the block grid or
  duplicated for the same block. Pinned by
  `tests/line_order_deep_multipart_read.rs` (byte-level storage
  permutation of a writer-produced two-part deep file must decode
  identically through both readers). Bounded fuzz regression clean
  (`parse_multipart_mixed` 646k runs, `parse_deep_scanline` 1.36M
  runs).
- Round-410 **PXR24 raw-fallback conformance bug** (caught by the new
  multilevel lossy tests — small mipmap tiles trip it). When zlib
  deflate did not shrink a PXR24 chunk, the encoder stored the
  intermediate reorganised (byte-plane + delta) stream, but the §0 raw
  fallback a conforming reader expects at
  `compressed_len == uncompressed_len` is the NATIVE interleaved chunk
  bytes — reference readers rejected such chunks with a corrupt-chunk
  decompress error. All five PXR24 encode sites (scanline, tiled,
  multi-part scanline, mixed scanline + mixed tiled) now apply the
  shared fallback against the native bytes (never emitting the bare
  reorganised stream), and `decode_pxr24_payload` detects the fallback
  by the native uncompressed length, matching the reference readers.
  Consequence pinned in tests: a raw-fallback PXR24 chunk carries FLOAT
  samples at **full precision** (the 24-bit reduction only applies on
  the deflate path), so encode→decode is idempotent per chunk shape
  from the first re-encode onward rather than always landing on the
  quantisation lattice (`multilevel_fixed_point` rewritten
  accordingly).

- Round-398 **multi-part `displayWindow` conformance bug** (found by the
  new independent-reader cross-validation). The multi-part **scanline**,
  **tiled** (ONE_LEVEL), **mipmap**, **ripmap**, and all four **deep**
  writers (`encode_exr_multipart`, `encode_exr_multipart_tiled`,
  `encode_exr_multipart_tiled_mipmap`,
  `encode_exr_multipart_tiled_ripmap`,
  `encode_exr_multipart_deep_scanline`,
  `encode_exr_multipart_deep_tiled`,
  `encode_exr_multipart_deep_tiled_mipmap`,
  `encode_exr_multipart_deep_tiled_ripmap`) each set **every** part's
  `displayWindow` equal to that part's own `dataWindow`. But the
  `displayWindow` is a file-global concept that must be **identical**
  across all parts of a multi-part file; only `dataWindow` is per-part.
  For equal-sized parts the two windows coincided and the bug was
  invisible — but a file mixing parts of different sizes emitted
  divergent per-part displayWindows and was rejected at open time by
  every conforming reader (generic "unable to open" error), even though
  our own parser round-tripped it. All eight writers now compute one
  file-global displayWindow (the bounding box / max extent of the part
  data windows, matching the already-correct mixed-part writer) and
  share it across parts. A fixed unequal-sized two-part scanline file is
  now **byte-identical** to the mixed writer's output and accepted by
  the reference readers; an unequal-sized two-part deep-scanline file is
  likewise now accepted. New `tests/multipart_display_window.rs` pins the
  invariant (binary-independent, CI-enforced) for the flat scanline /
  tiled / mipmap / ripmap and the deep-scanline part shapes; the new
  `independent_reader_validation.rs` adds `exrinfo` acceptance of an
  unequal-sized two-part file.

### Added

- Round-398 **independent-reader cross-validation** (`tests/independent_reader_validation.rs`):
  until now every reference-binary acceptance test drove the classic
  `Imf`-library reader (via `exrheader` / `exrmetrics`). This suite adds
  two opaque validators built on *different* codebases: `exrinfo`
  (the independent `OpenEXRCore` C decoder) must accept our scanline
  output for all seven emitted compression schemes (NONE / ZIP / ZIPS /
  RLE / PXR24 / B44 / B44A), and `exr2aces` (the ACES colour-conversion
  tool) must *consume* — not merely echo — a `chromaticities` header
  attribute to build its RGB→ACES matrix. A companion check writes a
  deliberately-not-BT.709 primary set and confirms `exrheader` echoes
  the exact red-x primary `0.7347`, catching any default-fill or
  wrong-endian write. All ten tests auto-skip with a printed reason when
  the tool is absent so CI hosts without an OpenEXR install stay green;
  locally (with the binaries present) all ten pass.

### Fixed

- anchor .gitignore Cargo.lock to crate root so tracked fuzz/Cargo.lock is not ignored (unsticks release-plz)

### Other

- post-optimisation sessions (mixed 638k + deep 2.0M runs clean); grown corpora
- BENCHMARKS.md with measured throughput tables + round-385 optimisation deltas
- specialise PXR24 byte-plane loops per pixel type (+40-48% decode)
- hoist pixel-type dispatch out of tile scatter; bench group for tiled decode
- hoist pixel-type dispatch out of scanline scatter/gather inner loops (+90% HALF, +244% FLOAT NONE decode)
- Criterion harness for scanline decode/encode across all compressions + half primitives
- typed envmap / preview / floatvector / deepImageState, exrheader-validated layouts
- sub-sampled luminance/chroma layouts through PXR24/B44/B44A, reference-validated

### Changed

- Round-385 **hot-loop optimisation, bench-driven**: the interleaved
  scanline scatter (`scatter_block_into_planes`, the decode path for
  every NONE / ZIP / ZIPS / RLE block and for the PXR24/B44 raw
  fallback) re-dispatched on the channel's pixel type and re-checked
  bounds for **every sample**. The pixel-type match is now hoisted out
  of the inner loop and each channel/row is processed as one
  bounds-checked span walked with exact-size chunks; the encoder's
  symmetric gather loop gets the same hoist. Truncated payloads that
  previously depended on caller-side size validation now yield a
  precise error from the scatter itself. Measured on the new bench
  (256×256×4ch): decode HALF NONE 1.40 → 2.68 GiB/s (+90%), decode
  FLOAT NONE 5.5 → 19.4 GiB/s (+244%), decode ZIP +25%, RLE +23%,
  PXR24 +24%, ZIPS +12%; encode NONE +6%. B44/B44A paths (own scatter)
  unchanged. Bit-exactness pinned by the existing 460+ tests, which
  all pass unchanged.

- Round-385 **PXR24 byte-plane loops specialised per pixel type**: the
  PXR24 decode prefix-sum walked `nbytes` byte planes with a per-sample
  inner loop and per-sample type dispatch, and the encode builder wrote
  each delta byte through recomputed `b·pw + x` indices. Both now split
  the channel/row span into per-plane sub-slices once and run a
  type-specialised zip loop (FLOAT 3-plane, HALF 2-plane, UINT
  4-plane), with the decode output span bounds-checked once per
  channel/row (precise error instead of relying on caller-side size
  validation). Measured: PXR24 decode +40% HALF / +47% FLOAT (scanline
  and tiled alike — now 1.09 / 2.35 GiB/s), PXR24 encode +6% / +9%.
  Bit-exactness pinned by the PXR24 validation suites (spec-reduction
  oracle + reference transcode), all passing unchanged.

- Round-385 **the tile scatter gets the same hoisted-dispatch shape**
  (`scatter_tile_into_planes`, the decode path for every flat tiled
  tile at every level mode, and the tiled raw fallback): per-tile-row
  single bounds check + type-dispatched exact-size chunk loops, with
  precise truncation errors. A new `decode_tiled_{half,float}` bench
  group (64×64 tiles) pins the result: tiled HALF NONE decode
  2.51 GiB/s / FLOAT NONE 15.5 GiB/s — on par with the optimised
  scanline path.

### Added

- Round-385 **post-optimisation fuzz validation**: fresh
  coverage-guided sessions over both targets after the scatter /
  PXR24 hot-loop rewrites — `parse_multipart_mixed` 638 k runs and
  `parse_deep_scanline` 2.02 M runs, both crash-free; grown corpora
  committed. The rewritten paths' truncation handling now surfaces
  precise errors from the scatter itself rather than relying solely on
  caller-side size validation.

- Round-385 **Criterion benchmark harness** (`benches/codec_benchmarks.rs`,
  new `criterion` dev-dependency): measures `parse_exr` decode and
  `encode_exr_scanline` encode throughput on a 256×256 four-channel
  (A,B,G,R) image across every supported compression scheme
  (NONE / RLE / ZIPS / ZIP / PXR24 / B44 / B44A) for HALF and FLOAT
  pixel types, plus the binary16 conversion primitives on the HALF hot
  path. Baseline (Apple Silicon, this machine): decode_half NONE
  1.40 GiB/s, ZIP 540 MiB/s, PXR24 651 MiB/s, B44 1.06 GiB/s;
  decode_float NONE 5.5 GiB/s; encode_half NONE ~970 MiB/s, ZIP
  235 MiB/s, B44 ~430 MiB/s; `half_to_f32` / `f32_to_half`
  ~1 Gelem/s. The ~4× per-byte gap between HALF and FLOAT NONE decode
  flagged the per-sample scatter loop as the next optimisation target.

- Round-385 **typed `envmap` / `preview` / `floatvector` /
  `deepImageState` attributes** — the last simple standard attribute
  types leave the `Other` passthrough. New `AttributeValue` variants:
  `EnvMap(EnvMap)` (single-byte projection selector — `0` renders as
  "latitude-longitude map", `1` as "cube-face map" in the `exrheader`
  validator; other bytes round-trip via `EnvMap::Unknown`),
  `Preview(Preview)` (two little-endian `u32` dimensions + `4·w·h`
  pixel bytes; the validator renders "W by H pixels" and refuses
  size/dimension mismatches, pinning the layout), `FloatVector(Vec<f32>)`
  (little-endian `f32` sequence, count implied by the outer size — the
  validator refuses non-multiple-of-4 payloads), and
  `DeepImageState(u8)` (single byte, stored verbatim — the validator
  refuses wider payloads). All layouts were derived and size-validated
  empirically against the opaque `exrheader` process (round-273
  methodology). The `preview` expected-size check runs 128-bit wide so
  hostile `u32::MAX × u32::MAX` dimensions error instead of overflowing
  (caught by the new hostile-dimensions test). New
  `tests/envmap_preview_attribute_roundtrip.rs` (7 tests): algebraic +
  full-file round-trips, on-disk layout pins, malformed-size rejection,
  and `exrheader` interop rendering checks.

- Round-385 **sub-sampled (luminance/chroma) layouts through the lossy
  compressors — validated**: new `tests/subsampled_lossy_validation.rs`
  (13 tests) pins PXR24 / B44 / B44A on channel lists carrying
  `xSampling` / `ySampling != 1` (the classic `Y` at 1×1 + `BY` / `RY`
  at 2×2 layout, and FLOAT 4:2:0). PXR24 self-roundtrips are asserted
  bit-exact against an independent in-test implementation of the
  observer-spec §1.1 24-bit reduction (single-chunk, partial trailing
  chunk, and odd ceil-sized chroma planes); B44 / B44A decodes are
  asserted to be fixed points across chunk splits (the 32-line chunk
  boundary lands mid-chroma-plane) and B44A's 3-byte flat blocks are
  shown to shrink flat chroma below plain B44. Reference cross-checks:
  `exrmetrics` transcodes our sub-sampled PXR24 / B44 (pLinear) / B44A
  bytes to NONE and the reference decode bit-matches ours; `exrheader`
  reports the 2×2 sampling factors. One reference constraint is pinned:
  the reference reader refuses to open sub-sampled files whose
  data-window extent is not a multiple of the sampling factor (our
  reader stays a permissive ceil-sized superset).

### Fixed

- Round-385 **release workflow unstuck — anchor the lockfile ignore to
  the crate root**: the `.gitignore` line `Cargo.lock` was unanchored,
  so it also matched the *committed* `fuzz/Cargo.lock` (the fuzz harness
  is a binary crate, whose lockfile is tracked on purpose). A file that
  is both tracked and ignored makes release-plz abort with "the working
  directory of this project has uncommitted changes", which kept the
  Release-plz workflow red on every push. The pattern is now
  `/Cargo.lock` (crate-root only), which keeps the library lockfile
  untracked while letting the fuzz lockfile stay tracked cleanly.

## [0.0.4](https://github.com/OxideAV/oxideav-openexr/compare/v0.0.3...v0.0.4) - 2026-07-03

### Changed

- Round-370 **Framework `Decoder` / `Encoder` shim now uses 16-bit RGBA
  (`Rgba64Le`)** instead of 8-bit `Rgba`. The decode shim clamps each
  HDR sample to [0, 1] and quantises to a little-endian `u16` per channel
  (8 bytes/pixel, `RR GG BB AA`); the encode shim reads `Rgba64Le` and
  inflates back to FLOAT in [0, 1]. This preserves far more of the EXR's
  tonal precision for the preview/thumbnail use case while keeping the
  same clamp-to-unit behaviour pending a true float pixel format in
  `oxideav-core`. The registered capability advertises `Rgba64Le`, and
  the encoder rejects other formats (including the old `Rgba`). New
  registry tests cover the 16-bit decode quantisation, a `Rgba64Le`
  encode round-trip through `parse_exr`, and the 8-bit reject.

### Fixed

- Round-382 **Flat-reader hardening sweep**: extending the hostile
  8-byte-window methodology (now both `0xFF` and `0x00` windows) to the
  flat readers found three more decode-path defects, all fixed:
  (1) the single-typed tiled reader's full-resolution scatter took the
  wire `(tx, ty)` tile indices unvalidated — a hostile index put the
  tile origin past the image and underflowed the edge-tile clip
  (`x1 - x0`); indices are now bounded against the tile grid.
  (2) the multi-level tiled reader multiplied `tx as u32 * tile_w`
  before its bounds check — negative or huge indices could overflow the
  multiply in debug builds; now `try_from` + `checked_mul` first.
  (3) `parse_exr_multipart` (homogeneous scanline) accepted channel
  sampling factors of zero off the wire and divided by zero in the
  chunk-size math — the same class fixed in the mixed reader; the
  single-part reader's `>= 1` validation is now applied per part. New
  `flat_hostile_window` suite sweeps scanline, tiled ONE_LEVEL /
  MIPMAP / RIPMAP, multi-part scanline and multi-part tiled files; the
  deep sweep also gained the `0x00` window.

- Round-382 **Dedicated deep-reader hardening sweep**: the same
  unchecked-arithmetic class fixed in the mixed reader existed across
  the dedicated deep readers — seven chunk walks (`deep multipart
  scanline`, single-part `deeptile`, deep MIPMAP / RIPMAP tiled, and
  their multi-part variants) summed `table_start + packed_table +
  packed_data` with unchecked `usize` addition over wire-supplied `u64`
  size fields, and three tiled walks bound-checked `block_off + 40`
  with an offset-table entry that can sit near `usize::MAX` — all
  debug-build add-overflow panics on hostile input. Every site now
  routes through one shared overflow-safe `deep_chunk_bounds` helper
  (the mixed reader's helper now delegates to it too) or an
  overflow-free header bound check. New `deep_hostile_sizes` suite
  slides an 8-byte `0xFF` window across every byte position of files
  from all eight deep writers and asserts the corresponding reader
  never panics.

- Round-382 **Mixed-reader hardening** (found by new adversarial tests):
  (1) the three deep chunk arms (`deepscanline`, ONE_LEVEL `deeptile`,
  multi-level `deeptile`) computed payload bounds with unchecked `usize`
  addition on wire-supplied `u64` size fields — a hostile value near
  `u64::MAX` was a debug-build add-overflow panic; now routed through an
  overflow-safe `deep_payload_bounds` helper that yields a precise EOF
  error. (2) a scanline part whose channel list carried a sampling
  factor of **zero** off the wire divided by zero in the chunk-size
  math; sampling factors are now validated `>= 1` at part
  classification. (3) the RIPMAP deep assembly derived its grid shape
  from ROUND_DOWN math even for ROUND_UP wire files (whose level counts
  differ), which could index out of bounds; the shape now derives from
  the enumerated levels themselves. New `multipart_mixed_hardening`
  suite: exhaustive truncation, exhaustive single-byte corruption (0xFF
  and 0x00 at every offset), corrupt `chunkCount`, unknown / relabelled
  tiledesc `level_mode`, hostile `u64` chunk sizes (max and half-max),
  and duplicated deep tile coordinates.

### Added

- Round-382 **Hostile-window coverage completed across every reader**:
  the flat sweep suite gains the homogeneous multi-part multi-level
  reader (`parse_exr_multipart_tiled_multilevel`, MIPMAP + RIPMAP
  fixtures) and a mixed-path deep-RIPMAP fixture, so every public parse
  entry point now sits under an exhaustive 8-byte `0xFF`/`0x00` window
  sweep. Post-fix fuzz sessions: `parse_multipart_mixed` 465 k further
  runs and `parse_deep_scanline` 1.18 M runs, both clean; grown corpora
  committed.

- Round-382 **`parse_multipart_mixed` fuzz target**: a second
  coverage-guided `cargo-fuzz` harness attacking the mixed multi-part
  reader — raw byte slices plus an overlay mode that splices fuzz bytes
  over the offset-table + chunk region of a writer-produced two-part
  file (flat scanline + multi-level deep MIPMAP tiled), so the fuzzer
  reaches the per-part chunk-shape dispatch, level/tile coordinate
  indexing and u64 deep chunk-size arithmetic without rediscovering a
  valid multi-part header chain. Initial session: 270 k runs clean;
  seed corpus committed.

- Round-382 **Kitchen-sink mixed coverage + black-box acceptance**: a
  round-trip test interleaving all eight supported mixed-part kinds in
  one file (flat scanline, flat ONE_LEVEL / MIPMAP / RIPMAP tiled, deep
  scanline, deep ONE_LEVEL / MIPMAP / RIPMAP tiled), plus external
  EXR-inspector acceptance runs over mixed files carrying multi-level
  deep parts (level modes reported correctly by two independent
  header readers).

- Round-382 **Multi-level (MIPMAP / RIPMAP) deep tiled parts in the mixed
  multi-part path**: `MultipartMixedPart` gains two new variants —
  `DeepTiledMipmap { pyramid }` and `DeepTiledRipmap { grid }` — so a
  single `encode_exr_multipart_mixed` file may now freely interleave
  multi-level **deep** tiled parts alongside flat `scanlineimage`,
  flat `tiledimage` (ONE_LEVEL / MIPMAP / RIPMAP), `deepscanline` and
  ONE_LEVEL `deeptile` parts. The mixed writer emits each deep level's
  tiles carrying their real `(lvlx, lvly)` indices in the 24-/44-byte
  tiled chunk header (MIPMAP walks the diagonal `lvlx == lvly`; RIPMAP
  walks `lvly`-outer / `lvlx`-inner), and the level mode travels in the
  per-part `tiles[tiledesc]` byte (`1` = MIPMAP, `2` = RIPMAP,
  ROUND_DOWN). `parse_exr_multipart_mixed` decodes these inline, surfaced
  as `MultipartMixedImage::DeepTiledMipmap(DeepMipmapTiledPart)` /
  `DeepTiledRipmap(DeepRipmapTiledPart)` (every pyramid level / grid cell
  recovered sample-for-sample), with new accessors
  `deep_tiled_mipmap()` / `deep_tiled_ripmap()` /
  `is_deep_tiled_mipmap()` / `is_deep_tiled_ripmap()`. Compression per
  deep part stays NONE / ZIPS / RLE (lossy PXR24 / B44 / B44A rejected on
  both encode and decode). The shared per-tile deep builders
  (`build_deep_tile_payload`) and decoders (`decode_deep_tile_body`,
  `assemble_deep_tiled_level`) are factored so the ONE_LEVEL and
  multi-level arms share one path. New tests cover MIPMAP + RIPMAP
  self-roundtrips at every deep compression, edge tiles on non-power-of-
  two images, and the lossy / short-pyramid / sub-sampled reject paths.
  This closes the last mixed-path layout gap — a mixed file can now mix
  **every** flat and deep, single- and multi-level part type in any
  order. Transforms follow `openexr-observer-spec.md` §0 chunk framing.

- Round-370 **PXR24 / B44 / B44A for multi-level (MIPMAP / RIPMAP) flat
  tiled parts in the mixed path**: extends the previous entry from
  ONE_LEVEL to the full pyramid/grid. `compress_tiled_level_tile` now
  delegates to the shared `compress_one_level_tile`, so each pyramid /
  RIPMAP-grid level's tiles reorganise through the same PXR24 byte-plane
  / B44 4×4-block builders (with the per-tile §0 raw-fallback); the
  multi-level reader already routed every level's tiles through the
  shared PXR24/B44-aware `scatter_tile_into_planes`, so decode needed no
  change. The earlier "multi-level mixed parts reject lossy" guards
  (encode `validate_tiled_common` + the reader) are lifted; only **deep**
  mixed parts still restrict to NONE / ZIP / ZIPS / RLE. New tests cover
  a MIPMAP-PXR24 and edge-tile RIPMAP-PXR24 round-trip plus a MIPMAP-B44
  HALF fixed-point check; the obsolete `mixed_multilevel_rejects_pxr24_*`
  test is rewritten as a round-trip assertion.

- Round-370 **PXR24 / B44 / B44A in the mixed multi-part path** (flat
  `scanlineimage` + ONE_LEVEL `tiledimage` parts): a mixed file may now
  carry `PXR24`, `B44` and `B44A` on its flat scanline and ONE_LEVEL
  tiled parts, alongside the existing NONE / ZIP / ZIPS / RLE. The
  encoder routes each scanline chunk / ONE_LEVEL tile through the shared
  `build_pxr24_block_payload` / `build_b44_block_payload` builders
  (per-chunk 24-bit byte-plane delta for PXR24; per-channel 4×4 block
  packing for B44/B44A, with the §0 raw-fallback per chunk / per tile);
  the reader routes scanline chunks through `decode_pxr24_payload` /
  `scatter_b44_block_into_planes` and ONE_LEVEL tiles through the
  already-PXR24/B44-aware shared tile decoder. Chunk grouping follows
  each scheme's lines-per-block (PXR24 = 16, B44/B44A = 32). Multi-level
  (MIPMAP / RIPMAP) flat tiled parts and all deep parts keep
  NONE / ZIP / ZIPS / RLE — lossy compression there is rejected on both
  encode and decode with a precise message. New tests cover the PXR24
  FLOAT 24-bit reduction (scanline + edge-tile tiled), the B44/B44A HALF
  fixed-point property (scanline + edge-tile tiled), B44A flat-block
  recovery, a three-part PXR24 + B44 + ZIP file, the multi-level lossy
  reject, and an external EXR header reader accepting the mixed
  PXR24+B44 wire format. Transforms follow `openexr-observer-spec.md`
  §§1–2.

- Round-344 **Mixed multi-part files now carry multi-level (MIPMAP /
  RIPMAP) flat tiled parts**: `encode_exr_multipart_mixed` /
  `parse_exr_multipart_mixed` gain two new `MultipartMixedPart` variants
  — `TiledMipmap { pyramid }` and `TiledRipmap { grid }` — so a single
  mixed file may now freely interleave `scanlineimage`, ONE_LEVEL
  `tiledimage`, MIPMAP `tiledimage`, RIPMAP `tiledimage`, `deepscanline`
  and ONE_LEVEL `deeptile` parts in any order. The flat tiled level mode
  travels in the per-part `tiles[tiledesc]` byte (`1` = MIPMAP, `2` =
  RIPMAP, ROUND_DOWN); multi-level tile chunks carry their real
  `(lvlx, lvly)` indices in the 24-byte tiled chunk header (levels-outer
  for MIPMAP's diagonal, `lvly`-outer/`lvlx`-inner for RIPMAP's 2-D
  grid). Decoded multi-level parts surface as
  `MultipartMixedImage::TiledMipmap` / `TiledRipmap` wrapping a
  `MultilevelTiledPart` (every pyramid/grid level recovered
  sample-for-sample). Compression per part stays NONE / ZIP / ZIPS / RLE;
  lossy PXR24/B44 and multi-level *deep* tiled parts are still rejected
  in the mixed path (deep multi-level keeps its dedicated readers). New
  tests cover per-compression MIPMAP + RIPMAP self-roundtrips, edge
  tiles, a six-part-kind file (scanline + ONE_LEVEL + MIPMAP + RIPMAP +
  deep scanline + deep tiled) round-tripping in one file, validation
  rejects, and a reference EXR validator binary accepting the mixed
  multi-level file. Resolves the README "mixed multi-part with
  multi-level tiled parts" gap.

- Round-339 **PXR24 + B44 / B44A for tiled and multi-part files**: the
  PXR24 and B44/B44A compressors now decode and encode beyond single-part
  scanline — through single-part tiled (ONE_LEVEL / MIPMAP / RIPMAP),
  multi-part tiled (single- and multi-level), and multi-part scanline
  files. A tile is treated as a self-contained `tw × th` block (origin
  row 0, 1×1 sampling), reusing the scanline block builders/decoders via
  a tile-shaped row spec; B44/B44A gain a dedicated per-channel-plane
  tile scatter mirroring the scanline path, with the shared raw-fallback
  applied per tile / per chunk. The tiled and multi-part scanline
  encoders gain matching emit support by reusing the (now `pub(crate)`)
  `build_pxr24_block_payload` / `build_b44_block_payload`. New roundtrip
  tests cover PXR24 FLOAT (exact vs the spec 24-bit reduction, incl.
  partial edge tiles), B44 HALF fixed-point self-roundtrip (incl. edge
  tiles), and B44A flat-block constant recovery, for both the tiled and
  multi-part paths. Transforms follow `openexr-observer-spec.md` §§1–2.

- Round-335 **B44 / B44A compression / encode (single-part scanline)**:
  the scanline encoder now emits `B44` and `B44A` (`src/b44.rs`
  `encode_b44_chunk` + `src/encoder.rs` `build_b44_block_payload`). A
  chunk is regrouped into per-channel contiguous planes; each HALF plane
  is tiled into 4×4 blocks with right-column / bottom-row edge
  replication. `pLinear` HALF channels pass through a forward "exp"
  (from-linear) quantisation LUT — *computed* from the documented closed
  form (`float_to_half(exp(half_to_float(x)/8))` with the §2.3 clamp at
  code word `0x558c → 0x7bff`) using this crate's bit-exact binary16
  conversions, not embedded from any array. Each block is packed by the
  monotone sign-magnitude remap, a smallest-6-bit-`shift` search with
  round-half-to-even `shiftAndRound`, the 2-D differencing tree (bias
  `0x20`), and — for non-linear channels — the `exactmax` `t[0]`
  correction (observer-spec §2.4). B44A additionally emits the 3-byte
  flat block (marker `0xfc`) for constant 4×4 regions (§2.5). The shared
  raw-fallback stores the interleaved uncompressed stream when the packed
  chunk would not be smaller. Validated by a self round-trip through our
  decoder (pixel-level fixed-point on non-linear channels), a reference
  cross-check (`exrmetrics` transcodes our B44/B44A bytes to NONE and the
  reference decode bit-matches ours, pLinear included), and ratio sanity
  checks (`tests/b44_encode_validation.rs`). The encoder's supported set
  is now NONE / ZIP / ZIPS / RLE / PXR24 / B44 / B44A.
- Round-331 **B44 / B44A decompression (single-part scanline)**: the
  fixed-ratio lossy HALF compressor and its flat-block variant are now
  decoded (`src/b44.rs`). A B44 chunk is regrouped into per-channel
  contiguous planes; each HALF plane is tiled into 4×4 blocks (14-byte
  packed, or B44A 3-byte flat marked by `b[2] >= 0x34`) with right-column
  / bottom-row edge replication, then the 2-D differencing tree rooted at
  `t[0]` is prefix-summed back and the monotone sign-magnitude remap
  inverted (observer-spec §2.2–2.5). `pLinear` HALF channels additionally
  pass through an inverse "log" (to-linear) dequantisation LUT, which is
  *computed* from the documented closed form
  (`float_to_half(8·log(half_to_float(x)))` with the §2.3 sentinel
  clamps) using this crate's bit-exact binary16 conversions — verified
  bit-exact against all 65 536 entries of the staged
  `tables/b44-log-table.csv`. FLOAT / UINT channels are copied raw and
  the shared raw-fallback (compressed length == uncompressed length) is
  honoured. Validated bit-exact against the reference's own B44 decode
  via `exrmetrics -z b44`/`b44a` re-conversion across single-block,
  odd-size edge-replication, flat-block, and non-linear cases
  (`tests/b44_decode_validation.rs`). Note OpenEXR 3.4.x's B44A decoder
  zeroes pLinear channels (its plain-B44 decoder of identical data does
  not), so pLinear validation runs on the self-consistent plain-B44 path;
  our decoder follows the observer-spec uniformly. Tiled / multi-part B44
  decode and all B44 encode remain follow-ups.
- Round-326 **PXR24 compression / encode (single-part scanline)**: the
  lossy 24-bit FLOAT compressor can now be written, completing the PXR24
  read+write pair for scanline images. `encode_exr_scanline` /
  `encode_exr_scanline_rgba_float_with` accept `Compression::Pxr24`. Each
  FLOAT sample is reduced to its 24-bit code (round the mantissa to 15
  bits, drop the low byte; inf/NaN handled per observer-spec §1.1), HALF
  and UINT pass through losslessly; the block is reorganised into
  per-row, per-channel, byte-plane-major form with most-significant-first
  horizontal deltas, then zlib-deflated. The universal raw-fallback rule
  is honoured: if deflate does not shrink the reorganised stream the raw
  bytes are stored and the decoder detects this by length. Validated by a
  self round-trip through our PXR24 decoder, an incompressible-data
  raw-fallback round-trip, and a reference cross-check where `exrmetrics`
  reads our PXR24 file and transcodes it to ZIP yielding the same spec-
  reduced pixels (`tests/pxr24_encode_validation.rs`). Tiled / multi-part
  PXR24 encode remain follow-ups.
- Round-321 **PXR24 decompression (single-part scanline)**: the lossy
  24-bit FLOAT compressor is now decoded. The block payload is
  zlib-inflated to a per-row, per-channel, byte-plane-major stream;
  each plane carries the most-significant-first horizontal deltas of the
  channel's samples, which are prefix-summed back into per-sample integer
  codes. FLOAT codes are reconstructed from their 24-bit form (the
  dropped low byte is implicitly zero), HALF and UINT are preserved
  losslessly. Multi-block images and odd widths are handled; an encoder
  raw-fallback (compressed == reorganised size) is detected. Validated
  bit-exact against the reference `exrmetrics -z pxr24` transcode plus
  the observer-spec §1.1 worked-fact reduction table
  (`tests/pxr24_decode_validation.rs`). PXR24 encode and tiled /
  multi-part PXR24 decode remain follow-ups.

### Fixed

- Round-318 **offset-table overflow hardening (untrusted input)**: each
  EXR data chunk is located through an offset table whose entries are
  absolute `u64` byte positions read straight off the wire. The decoder
  cast each entry to `usize` and then bounds-checked the chunk header
  with `block_off + 8 > bytes.len()` (scanline) or `tile_off + 20 >
  bytes.len()` (single-tile + multi-level tile). A hostile entry near
  `usize::MAX` overflowed the `+ N` *inside* the bounds check itself —
  a panic in debug builds, a wrap into an out-of-bounds slice (also a
  panic) in release — so a malformed file could crash the decoder before
  the past-EOF guard ever ran. All three offset-table dereference sites
  in `decoder.rs` (`parse_exr` scanline loop, `parse_exr` single-tile
  loop, `parse_exr_tiled_multilevel` loop) now compute the header end
  with `checked_add(..).filter(|e| *e <= len)` and the payload end with
  `checked_add(payload_size)`, returning a clean `ExrError::invalid`
  instead of unwinding. Well-formed files decode unchanged. New
  `tests/offset_table_overflow_hardening.rs` (5 tests) corrupts the
  first offset-table entry of a valid scanline / tiled / mipmapped file
  with `u64::MAX` (and a just-past-EOF value) and asserts each parser
  returns `Err` without panicking, plus a happy-path regression guard.
  fmt + clippy clean; all 184 library/integration tests pass.

- Round-309 **library-lockfile hygiene**: stop tracking the crate-root
  `Cargo.lock` (this is a library, so the resolved lockfile must not live
  in version control) and add a `.gitignore` carrying `/target` plus a
  `Cargo.lock` line. The previously-committed root lock pinned
  `oxideav-core` at a stale crates.io patch (`0.1.26`) while the umbrella
  patch table resolves the local path crate (`0.1.28`); an untracked lock
  removes that dual-version hazard and lets each consumer resolve the
  intended single version. The `fuzz/` binary crate keeps its own
  `Cargo.lock` (binaries pin their dependency graph; `fuzz/.gitignore`
  already excludes only build artefacts). No source changes; all 179
  library tests + every integration suite still pass; fmt + clippy clean.

### Added

- Round-303 **typed `m33d` / `m44d` double-precision matrix attributes**:
  the header attribute parser + encoder now model `m33d` (nine
  little-endian `f64` in row-major order, 72 bytes) and `m44d` (sixteen
  little-endian `f64`, 128 bytes) as the typed `AttributeValue::M33d` /
  `AttributeValue::M44d` variants — the double-precision companions of
  the existing `M33f` / `M44f`, completing the float/double matrix
  pairing alongside `v2f`/`v2d` and `v3f`/`v3d`. Both round-trip
  bit-exactly through `encode_attribute_value` / `parse_attribute_value`
  and through a full scanline header via `encode_exr_scanline` /
  `parse_exr`; payloads with the wrong byte length are rejected. Both
  are validated against the `exrheader` binary (invoked as an opaque
  process) in `tests/typed_attribute_roundtrip.rs`.

- Round-296 **`parse_deep_scanline` cargo-fuzz target** (`fuzz/`): a
  coverage-guided libfuzzer harness over `parse_exr_deep_scanline`,
  driving both raw fuzz bytes and a structurally valid deep file whose
  offset table + per-block headers are overlaid with fuzz-controlled
  bytes so the deep chunk arithmetic is reached without first
  rediscovering a valid header. ~265k execs/run, crash-free after the
  fixes below.

### Fixed

- Round-296 **deep-scanline hostile-input hardening** (found by the new
  fuzz target). A 64-bit per-block `packed_table` / `packed_data` size
  read off the wire overflowed the `table_start + packed_table` /
  `+ packed_data` offset sums (debug-build panic, silent wrap past the
  EOF bound in release); the chunk-header offsets now use checked
  arithmetic and reject out-of-range blocks. A `dataWindow` pairing
  `x_min = i32::MIN` with `x_max = i32::MAX` overflowed
  `Box2i::width()` / `height()`; the extent is now computed in `i64` and
  clamped into `u32`. `parse_exr_deep_scanline` additionally rejects a
  pixel grid larger than the input could possibly back before allocating
  the per-pixel sample-count buffer. 3 new regression tests.

- Round-282 **deep parts inside mixed multi-part files**:
  `encode_exr_multipart_mixed` / `parse_exr_multipart_mixed` now accept
  any combination of all four part types — `scanlineimage`,
  `tiledimage` (ONE_LEVEL), `deepscanline`, and `deeptile` (ONE_LEVEL)
  — in arbitrary order in one file. `MultipartMixedPart` gains
  `DeepScanline` / `DeepTiled` input variants (per-pixel sample counts
  + channel-major sample lists, mirroring the homogeneous deep
  multi-part writers); `MultipartMixedImage` gains matching output
  variants wrapping `DeepScanlinePart` / `DeepTiledPart`, plus
  `deep_scanline()` / `deep_tiled()` / `is_deep_scanline()` /
  `is_deep_tiled()` accessors. Compression per part: NONE/ZIP/ZIPS/RLE
  for flat parts, NONE/ZIPS/RLE for deep parts. The version field sets
  the `non_image` (0x800) bit alongside `multipart` (0x1000) when at
  least one part is deep. Multi-level tiled parts in a mixed file are
  still rejected with a redirect at the dedicated multi-level readers.
  Validated against `exrheader` (accepts the 4-type file and prints
  every part) and `exrmultipart -separate` (the 4-way split decodes
  bit-exactly back through `parse_exr`, `parse_exr_deep_scanline`, and
  `parse_exr_deep_tiled`). 7 new tests.

### Changed

- `MultipartMixedImage::image()` / `into_image()` now return
  `Option<&ExrImage>` / `Option<ExrImage>` (`None` for deep parts).
- The mixed multi-part writer now emits one shared `displayWindow` (the
  union of all part data windows) across every part instead of
  duplicating each part's `dataWindow`. The reference `exrheader`
  validator refuses multi-part files whose parts carry different
  `displayWindow` values, which previously made mixed files with
  distinct per-part dimensions unreadable by the reference tools (the
  pure-Rust reader accepted them either way).

### Added

- Round-273 **optional standard header-attribute types**: six previously
  `Other`-passthrough attribute types now parse + encode as typed
  `AttributeValue` variants. `v2d` (two LE `f64`, 16 bytes), `v3d`
  (three LE `f64`, 24 bytes), `rational` (`i32` numerator + `u32`
  denominator, 8 bytes — used by `framesPerSecond`), `timecode`
  (`Timecode { time_and_flags, user_data }`, two LE `u32`, 8 bytes; the
  `time_and_flags` word is stored verbatim and BCD `hours`/`minutes`/
  `seconds`/`frames` accessors decode the four time nibbles),
  `keycode` (`Keycode` — seven LE `i32` in the order film-mfc-code,
  film-type, prefix, count, perf-offset, perfs-per-frame,
  perfs-per-count; 28 bytes), and `stringvector` (a sequence of
  `i32`-length-prefixed UTF-8 entries, count implied by the outer
  attribute size). Each type's exact on-disk layout (field order, byte
  widths, BCD packing, keycode field ranges) was derived empirically
  from the opaque `exrheader` validator's text rendering. New
  `tests/optional_attribute_roundtrip.rs` adds algebraic round-trips,
  malformed-size rejection, a full-header round-trip through
  `parse_exr`, and an `exrheader` interop check (auto-skipped when the
  binary is absent). 9 new tests.

- Round-265 **typed `tiledesc` attribute inspector**. New
  `AttributeValue::TileDesc(TileDesc)` variant routes the 9-byte `tiles`
  attribute payload through the existing `crate::tiled::TileDesc` struct
  (`x_size`, `y_size` as `u32`; `level_mode`, `round_mode` as 4-bit
  nibbles). `parse_attribute_value` now decodes the `"tiledesc"` type
  name into the typed variant instead of falling through to
  `AttributeValue::Other { type_name: "tiledesc", .. }`. New
  `TileDesc::to_bytes() -> [u8; 9]` returns the on-disk packing (two LE
  `u32` then the packed mode byte = `(round_mode << 4) | level_mode`).
  `encode_attribute_value` emits the same 9 bytes under type-name
  `"tiledesc"`. The four call sites in `src/deep.rs` that previously
  inspected `Other { type_name: "tiledesc", data }` inline (the
  `parse_exr_deep_tiled` ONE_LEVEL routing, the
  `parse_exr_deep_tiled_mipmap` MIPMAP routing, the
  `parse_exr_deep_tiled_ripmap` RIPMAP routing, and their three
  multi-part siblings) all route through a new
  `crate::tiled::tiledesc_raw_from_attribute` helper that accepts BOTH
  the typed variant AND the legacy `Other` shape, so every encoder site
  that still writes `Other { type_name: "tiledesc", .. }` (round-40 +
  round-78 + round-124 + round-130 + round-181 + round-192 + round-196 +
  round-202 + round-208 + round-214 + round-220 + round-227 + round-232)
  keeps working unchanged. `tiledesc_from_attribute` similarly accepts
  both shapes. New test file `tests/tiledesc_attribute_roundtrip.rs`
  (11 tests) covers: (a) algebraic round-trip across every permitted
  `level_mode` ∈ {0,1,2} × `round_mode` ∈ {0,1} pair plus extreme
  `x_size`/`y_size` cases (1×1 minimum, large power of two, asymmetric
  non-power-of-two); (b) on-disk byte-layout pin (two LE `u32` followed
  by the packed mode byte 0x11 for MIPMAP+ROUND_UP); (c) error paths
  for short and oversize payloads; (d) full-file round-trip — generate
  a real tiled file via `encode_exr_tiled_rgba_float_with` and confirm
  the `tiles` attribute surfaces as the typed
  `AttributeValue::TileDesc(_)` after `parse_header`, repeated for
  NONE/ZIP/ZIPS compression to confirm the variant is independent of
  payload encoding; and (e) `exrheader` interop — opaque-process
  invocation on a generated tiled file asserts zero exit and the
  presence of the `tiles` attribute name in the emitted text
  (auto-skipped when `exrheader` is missing from `$PATH`). Three
  additional unit tests in `src/tiled.rs` cover the new `to_bytes`
  helper. Test count: 322 (+14).

- Round-247 **typed `box2f` attribute inspector**. New `AttributeValue::Box2f`
  variant + public `Box2f` struct (`x_min`, `y_min`, `x_max`, `y_max` as
  `f32`). `parse_attribute_value` accepts the `"box2f"` type-name with a
  16-byte payload (four little-endian `f32` packed in declaration order —
  identical field shape to `box2i` with `i32` swapped for `f32`); short
  or oversize payloads error. `encode_attribute_value` emits the same
  16-byte layout under type-name `"box2f"`. New test file
  `tests/box2f_attribute_roundtrip.rs` (11 tests) covers:
  (a) algebraic round-trip including signed extremes (`f32::{MIN, MAX,
  MIN_POSITIVE}`), `INFINITY` / `NEG_INFINITY`, `-0.0`, sub-normal
  patterns, and NaN bit-pattern preservation;
  (b) payload-size + LE byte-order pin against a hand-built
  `1.0 / 2.0 / 4.0 / 8.0` expected-bytes vector;
  (c) error paths for short and oversize payloads;
  (d) distinction from `box2i` — same 16-byte width but the two
  type-names parse into and encode out of distinct typed variants;
  (e) full scanline-file round-trip through `encode_exr_scanline` +
  `parse_exr` confirming a `renderRegion: box2f` attribute survives as
  the typed variant (asserts it doesn't fall through to `Other`); and
  (f) `exrheader` interop — the binary is invoked as an opaque process
  on a generated scanline file carrying the `box2f` attribute, asserting
  zero exit and the presence of the attribute name in the emitted text.
  Auto-skipped when `exrheader` is absent from `$PATH`. Test count: 308
  (+11).

- Round-238 **typed attribute inspectors** for nine additional EXR header
  attribute payload types: `int`, `double`, `string`, `v2i`, `v3i`, `v3f`,
  `m33f`, `m44f`, `chromaticities`. New `AttributeValue` variants `Int(i32)`,
  `Double(f64)`, `String(String)`, `V2i(i32, i32)`, `V3i(i32, i32, i32)`,
  `V3f(f32, f32, f32)`, `M33f([f32; 9])`, `M44f([f32; 16])`,
  `Chromaticities(Chromaticities)` (new public struct with CIE-xy `red_*`,
  `green_*`, `blue_*`, `white_*` fields). `parse_attribute_value` decodes
  these from on-disk payloads of the spec-table sizes
  (4 / 8 / 12 / 36 / 64 / 32 bytes + variable-length `string`) and
  `encode_attribute_value` round-trips them back to bit-identical bytes
  with the matching type-name string. The variable-length `string` payload
  uses the same on-disk shape this crate's multi-part writers already
  emit and cross-validate against `exrmetrics` (round 40): raw bytes,
  length carried by the outer attribute size field, no NUL terminator
  inside the payload. Existing call sites
  that consumed `AttributeValue::Other { type_name: "string", .. }` /
  `AttributeValue::Other { type_name: "int", .. }` (the multi-part
  `find_part_type` / `find_chunk_count` helpers and the deep-file
  `find_string_attr` / `find_int_attr` helpers) accept both the typed
  variant and the legacy `Other` shape, so producer code that still emits
  the `Other` form keeps working unchanged. New test file
  `tests/typed_attribute_roundtrip.rs` covers (a) algebraic round-trips
  for every new variant including `i32::{MIN,MAX}`, `f64::{MIN,MAX}`,
  NaN bit-pattern preservation, multi-byte UTF-8 strings, and
  alphabetic/identity matrices; (b) full scanline-file round-trips
  through `encode_exr_scanline` + `parse_exr` confirming the typed
  variant survives a full encode-then-parse with the bit-exact value;
  and (c) `exrheader` interop — the binary is invoked as an opaque
  process (input bytes in, stdout text out) on a generated scanline
  file carrying every new attribute type, and the test asserts a
  zero exit status plus the presence of every attribute name in the
  emitted text. Test count: 297 (+12).

- Round-232 multi-part **mixed** flat scanline + flat tiled WRITE + READ.
  New public API: `encode_exr_multipart_mixed`,
  `parse_exr_multipart_mixed`, `MultipartMixedPart`, `MultipartMixedImage`.
  A single multi-part file may now freely combine `type="scanlineimage"`
  and `type="tiledimage"` (ONE_LEVEL + ROUND_DOWN) parts in arbitrary
  order. Composes the round-40 multi-part scanline chunk shape
  (`i32 part_number, i32 Y, i32 size, payload`) with the round-192
  multi-part flat-tiled chunk shape (`i32 part_number, i32 tx, i32 ty,
  i32 lvlx, i32 lvly, i32 size, payload`) inside one file; the reader
  walks the offset tables linearly and dispatches the chunk-body shape
  via each part's declared `type` attribute. Version-field bits stay at
  `0x1000` (`multipart` only; `non_image` is for deep parts, `single_tile`
  is never set on multi-part files — the per-part `type` + `tiles`
  attribute carry the tile-ness signal). Per-part `chunkCount` matches
  the homogeneous writers: scanline = `ceil(height / scanlines_per_block)`,
  tiled = `tx_count * ty_count`. Per-tile payload layout is identical to
  the round-192 single-part / multi-part tiled writers (row-major within
  the tile, channels in alphabetical order, edge tiles store only the
  valid pixel rectangle). Sub-sampled channels are accepted on scanline
  parts but rejected on tiled parts (the chunk-body assumes 1×1 sampling,
  matching round-40 and round-192). Compression: NONE / ZIP / ZIPS / RLE
  per part. 11 new self-roundtrip tests cover 2-part `Scanline` +
  `Tiled` (both orderings) under ZIPS and NONE, 3-part RLE + ZIP + ZIP
  mixed-compression layouts, 13×9 non-power-of-two edge-tile cases
  paired with a matching scanline part, layouts where the two parts
  carry distinct dimensions (16×16 scanline + 24×16 tiled), and a
  UINT + HALF scanline part alongside a FLOAT tiled part. Reject paths
  cover empty parts, duplicate names, empty names, zero tile sizes,
  and sub-sampled channels on tiled parts. Multi-level tiled parts in a
  mixed file remain a followup (pure multi-level multi-part files keep
  using `parse_exr_multipart_tiled_multilevel`); mixed files with deep
  parts are a separate followup since the deep chunk shape carries three
  `u64` sizes plus a per-tile offset table rather than a single `i32`
  size + payload.

- Round-227 multi-part deep tiled **RIPMAP_LEVELS** WRITE + READ. New
  public API: `encode_exr_multipart_deep_tiled_ripmap`,
  `parse_exr_multipart_deep_tiled_ripmap`,
  `MultipartDeepRipmapTiledPart`, `DeepRipmapTiledPart`. Composes the
  round-181 multi-part deep-tiled chunk shape (`i32 part_number` prefix
  + `tx, ty, lvlx, lvly` + 3 u64 sizes + per-tile cumulative-inclusive
  offset table + non-interleaved channel-major sample data) with the
  round-214 single-part deep-tiled RIPMAP iteration order: per part,
  chunks walk the `(nx × ny)` grid `lvly`-outer / `lvlx`-inner, and
  within each cell INCREASING_Y row-major (ty outer, tx inner). The
  chunk header carries the explicit `(lvlx, lvly)` pair (axes
  independent per RIPMAP). Each part carries its own grid with possibly
  distinct level-(0,0) dimensions; per-part `chunkCount` is the sum
  over `nx * ny` cells of `ceil(cell_w / tile_x) *
  ceil(cell_h / tile_y)`. Version-field bits are `0x800 | 0x1000`
  (`non_image | multipart`); `single_tile` (0x200) MUST NOT be set —
  the `tiles[tiledesc, mode=0x02]` attribute + `type="deeptile"` carry
  the RIPMAP-deep signal. Compression: NONE / RLE / ZIPS per part (deep
  ZIP rejected to match the reference `exrinfo` validator and the
  round-130 / 181 / 208 / 214 / 220 deep-tiled writers). Concatenated
  per-part offset tables in part-order followed by chunk records in
  part-order. The reader uses a linear chunk scan (matching the
  multi-part deep-tiled ONE_LEVEL / MIPMAP readers) for robustness
  against zero-filled offset tables produced by `exrmultipart -combine`.
  Per-tile pixel-offset table holds `tile_h * tile_w` cumulative-
  inclusive i32 entries row-major within the tile's valid pixel
  rectangle (edge tiles trim to their valid extent); for NONE
  compression the reader also tolerates files that pad the table to
  the full `tile_x * tile_y * 4` bytes (matching the round-130 /
  round-208 / round-214 / round-220 deep-tiled discipline). 15 new
  self-roundtrip tests cover 2-part ZIPS, 3-part mixed NONE/RLE/ZIPS,
  13×9 non-power-of-two edge-tile RLE+ZIPS, and a layout where the two
  parts carry distinct level-(0,0) dimensions (16×16 + 24×16 with
  different tile sizes per part). Reject paths cover empty parts,
  duplicate names, ZIP compression, sub-sampled channels, and pyramid-
  row / column-length mismatches. The existing single-part deep
  RIPMAP entry (`parse_exr_deep_tiled_ripmap`), the ONE_LEVEL
  multi-part deep entry (`parse_exr_multipart_deep_tiled`), and the
  MIPMAP multi-part deep entry (`parse_exr_multipart_deep_tiled_mipmap`)
  all redirect their respective miscategorised files to the new entry
  instead of returning a generic unsupported / followup message.
  ROUND_DOWN only. This closes the deep-tiled matrix: every combination
  of {single-part, multi-part} × {ONE_LEVEL, MIPMAP_LEVELS,
  RIPMAP_LEVELS} now has dedicated WRITE + READ entries.

- Round-220 multi-part deep tiled **MIPMAP_LEVELS** WRITE + READ. New
  public API: `encode_exr_multipart_deep_tiled_mipmap`,
  `parse_exr_multipart_deep_tiled_mipmap`,
  `MultipartDeepMipmapTiledPart`, `DeepMipmapTiledPart`. Composes the
  round-181 multi-part deep-tiled chunk shape (`i32 part_number` prefix
  + `tx, ty, lvlx, lvly` + 3 u64 sizes + per-tile cumulative-inclusive
  offset table + non-interleaved channel-major sample data) with the
  round-208 single-part deep-tiled MIPMAP iteration order: per part,
  the chunks walk levels 0..N-1 ascending and within each level
  INCREASING_Y row-major (ty outer, tx inner) with `lvlx == lvly ==
  level` for the MIPMAP diagonal. Each part carries its own pyramid
  with possibly distinct level-0 dimensions; `chunkCount` is the
  per-part sum over levels of `ceil(level_w / tile_x) *
  ceil(level_h / tile_y)`. Version-field bits are `0x800 | 0x1000`
  (`non_image | multipart`); `single_tile` (0x200) MUST NOT be set —
  the `tiles[tiledesc, mode=0x01]` attribute + `type="deeptile"` carry
  the MIPMAP-deep signal. Compression: NONE / RLE / ZIPS per part
  (deep ZIP rejected to match the reference `exrinfo` validator and
  the round-130 / 181 / 208 deep-tiled writers). Concatenated offset
  tables in part-order followed by chunk records in part-order. The
  reader uses a linear chunk scan (matching the multi-part deep-tiled
  ONE_LEVEL reader) for robustness against zero-filled offset tables
  produced by `exrmultipart -combine`. Per-tile pixel-offset table
  holds `tile_h * tile_w` cumulative-inclusive i32 entries row-major
  within the tile's valid pixel rectangle (edge tiles trim to their
  valid extent); for NONE compression the reader also tolerates files
  that pad the table to the full `tile_x * tile_y * 4` bytes (matching
  the round-130 single-part deep-tiled discipline). 11 new self-
  roundtrip tests cover 2-part ZIPS, 3-part mixed NONE/RLE/ZIPS,
  13×9 non-power-of-two edge-tile RLE+ZIPS, and a layout where the two
  parts carry distinct level-0 dimensions (16×16 + 24×16 with different
  tile sizes per part). Reject paths cover empty parts, duplicate
  names, ZIP compression, and pyramid-length mismatches. The
  single-part deep MIPMAP entry (`parse_exr_deep_tiled_mipmap`) and
  the ONE_LEVEL multi-part deep entry (`parse_exr_multipart_deep_tiled`)
  both now redirect their respective miscategorised files to the new
  entry instead of returning the generic unsupported-multipart /
  unsupported-MIPMAP message. ROUND_DOWN only; multi-part deep tiled
  RIPMAP_LEVELS is the only remaining followup on the deep-tiled
  matrix.
- Round-214 single-part deep tiled **RIPMAP_LEVELS** WRITE + READ. New
  public API: `encode_exr_deep_tiled_ripmap`, `parse_exr_deep_tiled_ripmap`,
  `DeepRipmapTiledInput`, `DeepRipmapTiledLevelInput`,
  `DeepRipmapTiledImage`, `DeepTiledRipmapCell`. Composes the round-130
  single-part deep-tiled chunk shape (`tx, ty, lvlx, lvly` + 3 u64 sizes +
  per-tile cumulative-inclusive offset table + non-interleaved
  channel-major sample data) with the round-124 single-part flat RIPMAP
  iteration order: the offset table walks the grid `lvly`-outer
  `lvlx`-inner across `(nx × ny)` cells and within each cell
  INCREASING_Y row-major (ty outer, tx inner). Cell `(lvlx, lvly)` has
  dimensions `(mipmap_level_dim(w, lvlx), mipmap_level_dim(h, lvly))`
  and the chunk header carries the explicit `(lvlx, lvly)` pair (the two
  axes are independent for RIPMAP, unlike the MIPMAP diagonal).
  Version-field convention follows the round-130 / round-208 single-part
  deep-tiled discipline: only the `non_image` (0x800) bit is set (the
  `tiles[tiledesc, mode=0x02]` attribute + `type="deeptile"` string
  attribute carry the 2-D-reduction-grid signal; `single_tile` 0x200
  MUST NOT be set). Per-tile pixel-offset table holds `tile_h * tile_w`
  cumulative-inclusive i32 entries row-major within the tile's valid
  pixel rectangle. Edge tiles trim to their valid extent in both encoder
  and decoder; for NONE compression the reader also accepts the
  reference encoder's `tile_x * tile_y * 4` padded-table convention.
  Per-file `chunkCount` = sum over the `nx * ny` cells of
  `ceil(cell_w / tile_x) * ceil(cell_h / tile_y)`. Compression NONE /
  RLE / ZIPS (deep ZIP rejected to match the round-130 / round-208
  single-part deep-tiled discipline and the reference `exrinfo`
  validator). ROUND_DOWN only. The round-130 `parse_exr_deep_tiled`
  reader now redirects RIPMAP files to the new entry alongside its
  MIPMAP redirect, and `parse_exr_deep_tiled_mipmap` rejects RIPMAP
  files with a pointer to the new entry alongside its existing
  ONE_LEVEL guard. 16 new unit tests in `src/deep.rs` cover NONE 16×16
  in 8×8 / ZIPS 24×16 in 8×4 (edge tiles in many cells) / RLE 13×9 in
  4×4 (multi-axis edge tiles) / version-field-bit invariants /
  rejection of ZIP, wrong y-level / x-level grid shapes, sub-sampled
  channels, zero tile size, empty grid / the four
  `parse_exr_deep_tiled[_mipmap|_ripmap]` cross-redirect pointers /
  a non-power-of-two 16×12 grid. 2 new integration tests in
  `tests/deep_validation.rs`: `exrheader` accepts our deep-tiled RIPMAP
  16×16-in-8×8 file with `deeptile` + rip-map level-mode output, and a
  pure-Rust 24×16-in-8×4 ZIPS full-grid round-trip exercising the
  public-API import path.

- Round-208 single-part deep tiled **MIPMAP_LEVELS** WRITE + READ. New
  public API: `encode_exr_deep_tiled_mipmap`, `parse_exr_deep_tiled_mipmap`,
  `DeepMipmapTiledInput`, `DeepMipmapTiledLevelInput`,
  `DeepMipmapTiledImage`, `DeepTiledMipmapLevel`. Composes the round-130
  single-part deep-tiled chunk shape (`tx, ty, lvlx, lvly` + 3 u64 sizes +
  per-tile cumulative-inclusive offset table + non-interleaved
  channel-major sample data) with the round-78 single-part flat
  MIPMAP_LEVELS iteration order: the offset table walks levels `0..N-1`
  ascending and within each level INCREASING_Y row-major (ty outer, tx
  inner); the chunk header carries `lvlx == lvly == level` (the MIPMAP
  diagonal). Version-field convention mirrors the round-130 single-part
  deep-tiled writer: only the `non_image` (0x800) bit is set (the
  `tiles[tiledesc, mode=0x01]` attribute + `type="deeptile"` string
  attribute carry the multi-level deep-tile signal; `single_tile` 0x200
  MUST NOT be set). Per-tile pixel-offset table holds `tile_h * tile_w`
  cumulative-inclusive i32 entries row-major within the tile's valid
  pixel rectangle. Edge tiles trim to their valid extent in both encoder
  and decoder; for NONE compression the reader also accepts the
  reference encoder's `tile_x * tile_y * 4` padded-table convention.
  Per-file `chunkCount` = sum over levels of
  `ceil(level_w / tile_x) * ceil(level_h / tile_y)`. Compression NONE /
  RLE / ZIPS (deep ZIP rejected to match the round-130 single-part
  deep-tiled discipline and the reference `exrinfo` validator).
  ROUND_DOWN only. The round-130 `parse_exr_deep_tiled` reader now
  redirects MIPMAP files to the new entry rather than rejecting them
  outright (`(mode & 0x0F) == 0x01` surfaces a pointer message). 10 new
  unit tests in `src/deep.rs` cover NONE 16×16 in 8×8 / ZIPS 24×16 in
  8×4 (edge tiles at every level) / RLE 13×9 in 4×4 (multi-axis edge
  tiles) / version-field-bit invariants (non_image MUST be set;
  multipart, single_tile MUST NOT be set) / rejection of ZIP, wrong
  pyramid length, sub-sampled channels, zero tile size, empty pyramid /
  the `parse_exr_deep_tiled` → `parse_exr_deep_tiled_mipmap` redirect
  pointer / the symmetric ONE_LEVEL-rejection guard in
  `parse_exr_deep_tiled_mipmap` / a non-power-of-two 16×12 pyramid.
  2 new integration tests in `tests/deep_validation.rs`: `exrheader`
  accepts our deep-tiled MIPMAP 16×16 in 8×8 file with `deeptile` +
  mip-map level-mode output, and a pure-Rust 24×16-in-8×4 ZIPS full
  pyramid round-trip exercising the public-API import path.

- Round-202 multi-part flat (non-deep) **RIPMAP_LEVELS** TILED WRITE +
  READ. New public API: `encode_exr_multipart_tiled_ripmap`,
  `MultipartRipmapTiledPart`. Composes the round-124 single-part
  RIPMAP_LEVELS encoder with the round-192 multi-part flat-tiled
  envelope: per-part `tiles[tiledesc, level_mode=2]` +
  `type="tiledimage"` carry the 2-D-reduction-grid signal; only the
  multipart (0x1000) version-field bit is set (the `single_tile` 0x200
  bit is NOT set, mirroring the round-192 multi-part flat-tiled and
  round-196 MIPMAP multi-part writers). Each chunk on disk is `i32
  part_number, i32 tx, i32 ty, i32 lvlx, i32 lvly, i32 size,
  payload[size]` (24 bytes of chunk header). RIPMAP convention: `lvlx`
  and `lvly` are independent; iteration walks `lvly`-outer
  `lvlx`-inner across the grid, then ty-outer tx-inner (INCREASING_Y
  row-major) within each `(lvlx, lvly)` cell — matching the single-part
  RIPMAP writer's order and the decoder's `compute_total_tiles` RIPMAP
  branch. Per-part `chunkCount` = sum over the `nx * ny` cells of
  `ceil(cell_w / tile_x) * ceil(cell_h / tile_y)`. Compression NONE /
  ZIP / ZIPS / RLE per part. ROUND_DOWN only. The companion reader is
  the existing `parse_exr_multipart_tiled_multilevel`, whose former
  `level_mode == 2` rejection is gone and which now enumerates the full
  2-D RIPMAP grid alongside ONE_LEVEL and MIPMAP_LEVELS parts using the
  same linear chunk-scan strategy. `parse_exr_multipart_tiled` also now
  redirects RIPMAP multi-part files to
  `parse_exr_multipart_tiled_multilevel` alongside the existing MIPMAP
  redirect. 10 new unit tests in `src/multipart_ripmap_encoder.rs` cover
  2-part NONE / 3-part mixed-compression / 13×9-tile-4 edge tiles ZIPS /
  version-field-bit invariants (multipart=0x1000, single_tile MUST NOT
  be set, non_image MUST NOT be set) / rejection of empty parts list /
  duplicate names / bad grid shape / unsupported compression (PIZ) /
  sub-sampled channels / ONE_LEVEL-reader redirect. 3 new integration
  tests in `tests/multipart_ripmap_validation.rs`: `exrheader` accepts
  the file with the expected "rip-map" + "tiledimage" + per-part names
  dump; `exrmultipart -separate` splits each part into a single-part
  RIPMAP file that our `parse_exr_tiled_multilevel` decodes back to the
  source grid sample-for-sample; pure-Rust 3-part mixed-compression
  self-roundtrip on `(24×16 ZIP, 16×16 ZIPS, 13×9 RLE)` exercising the
  public-API import path.

- Round-196 multi-part flat (non-deep) **multi-level** TILED WRITE + READ.
  New public API: `encode_exr_multipart_tiled_mipmap`,
  `parse_exr_multipart_tiled_multilevel`, `MultipartMipmapTiledPart`,
  `MultilevelTiledPart`. Composes the round-78 single-part MIPMAP_LEVELS
  encoder with the round-192 multi-part flat-tiled envelope: per-part
  `tiles[tiledesc, level_mode=1]` + `type="tiledimage"` carry the
  multi-level tile-ness signal; only the multipart (0x1000) version-field
  bit is set (the `single_tile` 0x200 bit is NOT set, mirroring the
  multi-part deep-tiled discipline). Each chunk on disk is
  `i32 part_number, i32 tx, i32 ty, i32 lvlx, i32 lvly, i32 size,
  payload[size]` (24 bytes of chunk header + the compressed/raw
  payload). MIPMAP convention `lvlx == lvly == level` (the diagonal of
  the `(lvlx, lvly)` grid). Per-part `chunkCount` = sum over levels of
  `ceil(level_w / tile_x) * ceil(level_h / tile_y)`. The reader uses
  the same linear-scan strategy as `parse_exr_multipart_tiled` /
  `parse_exr_multipart_deep_tiled` to remain robust against zero-filled
  offset tables. Compression NONE / ZIP / ZIPS / RLE per part.
  ROUND_DOWN only. 8 new unit tests in `src/multipart_mipmap_encoder.rs`
  cover 2-part NONE / 3-part mixed-compression / 13×9-tile-4 edge tiles
  ZIPS / version-field-bit invariants (multipart=0x1000, single_tile MUST
  NOT be set, non_image MUST NOT be set) / rejection of empty parts list
  / duplicate names / wrong pyramid length / unsupported compression
  (PIZ) / sub-sampled channels. 3 new integration tests in
  `tests/multipart_mipmap_validation.rs`: `exrheader` accepts the file
  with the expected "mip-map" + "tiledimage" + per-part names dump;
  `exrmultipart -separate` splits each part into a single-part MIPMAP
  file that our `parse_exr_tiled_multilevel` decodes back to the source
  pyramid sample-for-sample; pure-Rust 3-part mixed-compression
  self-roundtrip on `(24×16 ZIP, 16×16 ZIPS, 13×9 RLE)` exercising the
  public-API import path. `parse_exr_multipart_tiled` now points
  multi-level multi-part tiled files at the new entry rather than
  rejecting them outright (both the header-level `level_mode != 0`
  branch and the chunk-level `lvlx != 0 || lvly != 0` branch surface
  pointer messages).

## [0.0.3](https://github.com/OxideAV/oxideav-openexr/compare/v0.0.2...v0.0.3) - 2026-05-30

### Other

- round 192: multi-part flat tiled WRITE + READ (type="tiledimage")
- scrub openexr.com citations to neutral phrasing (Task #1240)
- point parse_exr_deep_tiled multipart-rejection at the new entry
- round 181: multi-part deep TILED WRITE + READ (type="deeptile")
- round 174: full-pyramid READ for tiled MIPMAP_LEVELS / RIPMAP_LEVELS
- round 130: single-part deep tiled WRITE + READ (type="deeptile")
- round 127: multi-part deep scanline WRITE
- round 124: RIPMAP_LEVELS tiled-output encoder
- round 92: multi-part deep scanline READ
- round 78: MIPMAP_LEVELS tiled-output encoder
- round 73: sub-sampled channel encoder + deep scanline read/write scaffold

### Added

- Round-192 multi-part flat (non-deep) TILED WRITE + READ. New public
  API: `encode_exr_multipart_tiled`, `parse_exr_multipart_tiled`,
  `MultipartTiledPart`. Each part is `type="tiledimage"` ONE_LEVEL +
  ROUND_DOWN tiled with NONE/ZIP/ZIPS/RLE compression. File envelope
  mirrors the round-40 multi-part scanline writer (version-field bit
  0x1000 only — the `single_tile` 0x200 bit is NOT set; per-part
  `tiles[tiledesc]` + `type="tiledimage"` carry the tile-ness signal,
  matching the round-181 multi-part deep-tiled discipline). On disk
  each tile chunk is `i32 part_number, i32 tx, i32 ty, i32 lvlx,
  i32 lvly, i32 size, payload[size]` (24 bytes of chunk header + the
  compressed/raw payload). Per-tile payload layout — row-major within
  the tile, channels in alphabetical order, edge tiles trimmed to
  their valid pixel rectangle — is byte-identical to the single-part
  tiled writer, so each split-out part is a normal flat tiled file
  the existing `parse_exr` reader handles unchanged. Reader uses a
  linear chunk scan (same robustness pattern as `parse_exr_multipart`
  and `parse_exr_multipart_deep_tiled`) so zero-filled offset tables
  still decode correctly. Per-part attribute set: standard required
  attributes + the mandatory `name` + `tiles[tiledesc]` (ONE_LEVEL +
  ROUND_DOWN) + `type[string="tiledimage"]` + `chunkCount`.
  `parse_exr_multipart` now points `tiledimage` parts at the new
  entry rather than mis-parsing them as scanline chunks. 7 new
  unit tests in `src/multipart_tiled_encoder.rs` cover 2-part NONE
  + 3-part NONE/ZIPS/RLE mixed-compression round-trip, 13×9-in-4×3
  ZIP edge-tile round-trip, rejection of empty parts list / duplicate
  names / sub-sampled channels, and the routing assertion that
  `parse_exr_multipart` redirects `tiledimage` parts to
  `parse_exr_multipart_tiled`. 3 new integration tests in
  `tests/multipart_tiled_validation.rs`: `exrheader` accepts the
  multi-part tiled file (validates `type="tiledimage"` + part-name
  output), `exrmultipart -separate` splits it into per-part tiled
  files that round-trip pixel-exact through `parse_exr`, and a pure
  self-roundtrip on a 3-part mixed-compression 24×16-in-8×8 layout
  exercising the public-API import path.

### Changed

- Round-189 docs scrub. Removed every citation of the tainted
  `openexr.com` project-shipped docs URL (Task #1240) from `README.md`,
  `CHANGELOG.md`, `Cargo.toml` (crate description), and all `src/` +
  `tests/` doc-comments. 57 occurrences replaced with neutral phrasing
  — "the OpenEXR file format spec", "the OpenEXR Technical
  Introduction", "the reference `exrinfo` validator", "the reference
  encoder", etc. The format name "OpenEXR" itself is just a format
  identifier and stays. The `exrheader` / `exrinfo` / `exrmetrics` /
  `exrmaketiled` binaries remain referenced as opaque black-box
  validator processes, which is permitted by the round allow-list.
  No functional code changes; all 178 tests still pass; standalone
  (no-default-features) build still green. Rationale: per
  `docs/image/openexr/README.md` policy notice (2026-05-24), the
  `openexr.com` documentation site is rendered from project-shipped
  `.rst` sources, which creates a derivative-work relationship with
  the reference implementation regardless of the BSD-3-Clause licence
  and therefore taints clean-room reimplementations' independent
  copyright.

### Added

- Round-181 multi-part deep TILED WRITE + READ. New public API:
  `encode_exr_multipart_deep_tiled`, `parse_exr_multipart_deep_tiled`,
  `MultipartDeepTiledPart`, `DeepTiledPart`. Composes the round-127
  multi-part deep-scanline envelope (version-field bits 0x1800 =
  multipart + non_image; concatenated per-part headers terminated by a
  double NUL; concatenated per-part offset tables) with the round-130
  single-part deep-tiled chunk shape, prefixed per chunk by
  `i32 part_number`. Each tile chunk on disk is
  `i32 part_number, i32 tx, i32 ty, i32 lvlx, i32 lvly, u64 packed_table,
  u64 packed_data, u64 unpacked_data, packed_table_bytes,
  packed_sample_bytes` (44 bytes of header + the two byte blobs).
  Per-part attributes mirror the single-part deep-tiled writer plus the
  mandatory `name` attribute: `channels`, `chunkCount[int]`,
  `compression`, `dataWindow`, `displayWindow`, `lineOrder`,
  `maxSamplesPerPixel[int]`, `name[string]`, `pixelAspectRatio`,
  `screenWindowCenter`, `screenWindowWidth`, `tiles[tiledesc]` (ONE_LEVEL
  + ROUND_DOWN), `type[string="deeptile"]`, `version[int=1]`. The reader
  uses the same linear-scan strategy as `parse_exr_multipart` and
  `parse_exr_deep_multipart` to remain robust against zero-filled
  offset tables. Compression NONE / RLE / ZIPS (deep ZIP rejected to
  match the reference `exrinfo` validator and the single-part
  deep-tiled discipline). NONE-compressed pixel-offset tables accept
  both the canonical `tw * th * 4`-byte size and the `tile_x * tile_y *
  4`-byte padded size emitted by the reference encoder (mirrors
  the single-part deep-tiled reader). Edge tiles are trimmed to their
  valid pixel rectangle in both encoder and decoder. 8 new unit tests
  in `src/deep.rs` cover: 2-part ZIPS roundtrip + version-field bit
  invariants (multipart=0x1000, non_image=0x800, single_tile MUST NOT
  be set), 3-part NONE/RLE/ZIPS mixed-compression roundtrip, 13×9-in-
  4×3 edge-tile roundtrip, rejection of empty parts list, duplicate
  names, deep ZIP, single-part deep-tiled bytes, and multi-part deep-
  scanline bytes — plus an all-zero-samples-in-one-part edge case. The
  remaining followups in this codepath (multi-level deep tiled
  MIPMAP/RIPMAP, single- and multi-part) are tracked in
  `lib.rs`.
- Round-174 full-pyramid READ for tiled `MIPMAP_LEVELS` / `RIPMAP_LEVELS`
  files. New public API: `parse_exr_tiled_multilevel`, `MultilevelTiledImage`,
  `TiledLevel`. The existing `parse_exr` continues to return only the
  full-resolution level (no behaviour change for callers that already
  used it on a multi-level file). The new entry point decodes every
  level: ONE_LEVEL files surface as a single-entry `levels` vector;
  MIPMAP files surface levels `0..N-1` with `level_x == level_y`; RIPMAP
  files surface the full 2-D grid in the spec's iteration order (`lvly`
  outer, `lvlx` inner), with each cell sized to `mipmap_level_dim(w,
  lvlx) × mipmap_level_dim(h, lvly)` and its own per-channel f32 plane.
  Compression NONE / ZIP / ZIPS / RLE supported (others rejected with a
  clear `Unsupported` error pointing at the same compression-rejection
  set the rest of the crate uses). The existing `compute_total_tiles`
  helper drives offset-table sizing; per-tile chunk lookup is by
  `(lvlx, lvly)` not by index, so a malformed offset table that carries
  an unknown level produces an actionable error. Pure-Rust round-trip
  tests in `tests/multilevel_read_validation.rs` encode pyramids via
  the existing `encode_exr_tiled_mipmap` / `encode_exr_tiled_ripmap`
  writers (6-level MIPMAP at 32×32, 5×4 = 20 cell RIPMAP at 16×8, plus
  a non-power-of-two MIPMAP at 16×12) and confirm every sample of every
  level matches the input bit-exactly. Backward-compat test pins
  `parse_exr` level-0 against `parse_exr_tiled_multilevel` level
  `(0, 0)`. The encoder side keeps its existing `exrmetrics --convert`
  + `exrmaketiled -r` cross-validation in
  `tests/{mipmap,ripmap}_encoder_validation.rs`.
- Round-130 single-part deep TILED WRITE + READ. New public API:
  `encode_exr_deep_tiled`, `parse_exr_deep_tiled`, `DeepTiledInput`,
  `DeepTiledImage`. Emits / consumes single-part deep-tiled files with
  `type = "deeptile"`, the `tiles[tiledesc]` attribute (ONE_LEVEL +
  ROUND_DOWN), `chunkCount = tx_count * ty_count`, `version = 1`, and
  `maxSamplesPerPixel`. Empirical version-field discovery: single-part
  deep tiled sets the `non_image` (0x800) bit ONLY — `exrheader`
  rejects files that also set `single_tile` (0x200) here. Each tile
  chunk on disk: `i32 tx, i32 ty, i32 lvlx, i32 lvly, u64 packed_table,
  u64 packed_data, u64 unpacked_data, packed_table_bytes,
  packed_sample_bytes`. Per-tile offset table is `tw * th * 4` bytes of
  cumulative i32 entries (row-major within the tile's valid rectangle)
  for compressed chunks; the reader additionally accepts the reference
  encoder's NONE-compression convention of padding to
  `tile_x * tile_y * 4` bytes so files produced by `exrmetrics --convert
  -z none` round-trip cleanly. Sample data is non-interleaved
  (channel-major within each tile). Compression NONE / RLE / ZIPS (deep
  ZIP rejected to match the reference `exrinfo` validator). The
  reader trims edge tiles to their valid pixel rectangle and reassembles
  channel samples into pixel-scan row-major order before return, so
  callers don't have to know the file was tiled. Tests in `src/deep.rs`
  (9 unit tests covering NONE/ZIPS/RLE self-roundtrip, 13×9-in-4×4 edge
  tiles, all-zero samples, ZIP rejection, sub-sampled rejection,
  rejection of flat / scanline-deep files) + `tests/deep_validation.rs`
  (6 cross-validation tests: `exrheader` accepts the file with the
  expected `deeptile` / `tiles` dump, `exrmetrics --convert -z none`
  round-trips NONE / ZIPS / RLE / edge-tile cases bit-exactly back
  through `parse_exr_deep_tiled`, plus a 23×17-in-6×5 pure-Rust
  roundtrip). MIPMAP/RIPMAP deep tiled + multi-part deep tiled are
  followups.
- Round-127 multi-part deep scanline WRITE. New public API:
  `encode_exr_multipart_deep_scanline`, `MultipartDeepScanlinePart`.
  Emits files with version-field bits 0x1800 (multipart + non_image) set,
  per-part `type = "deepscanline"` + `name` + `chunkCount` + `version=1`
  + `maxSamplesPerPixel`, concatenated per-part offset tables (one
  `u64` per chunk, populated with real chunk offsets), then chunks each
  prefixed with `i32 part_number` followed by the standard deep chunk
  record `i32 Y, u64 packed_table, u64 packed_data, u64 unpacked_data,
  table_bytes, data_bytes`. Compression NONE / RLE / ZIPS (deep ZIP
  continues to be rejected — matches `exrinfo`). Self round-trips
  through `parse_exr_deep_multipart`; cross-validated against
  `exrheader` (file accepted, each part dump mentions its name +
  `deepscanline`) and against `exrmultipart -separate`, which splits
  our file into per-part single-part deep .exrs each readable by
  `parse_exr_deep_scanline` with bit-exact channel data. Tests in
  `src/deep.rs` (7 unit tests) + `tests/deep_validation.rs` (4 cross-
  validation tests). Deep-tiled WRITE (`type = "deeptile"`) remains a
  followup.
- Round-124 `RIPMAP_LEVELS` tiled-output encoder. New public API:
  `encode_exr_tiled_rgba_float_ripmap_box_filter`,
  `encode_exr_tiled_ripmap`, `build_box_filter_ripmap`,
  `ripmap_level_counts_round_down`, plus the `RipmapPyramid` /
  `RipmapLevel` types. Writes single-part tiled EXR files with the full
  2-D reduction grid (`tiledesc.level_mode = 2`, ROUND_DOWN): x-levels
  reduce width only, y-levels reduce height only, so cell `(lvlx, lvly)`
  is `mipmap_level_dim(w, lvlx) × mipmap_level_dim(h, lvly)`. The offset
  table and chunk stream walk `lvly` outer, `lvlx` inner, INCREASING_Y
  row-major within each level (matching the decoder's existing RIPMAP
  `compute_total_tiles` ordering). NONE / ZIP / ZIPS / RLE compression.
  `build_box_filter_ripmap` generates a default separable 2× box-filter
  grid; callers needing custom filtering supply their own `RipmapPyramid`.
  Cross-validated against `exrmetrics --convert -z none` (decodes our
  grid back to a scanline file pixel-exactly at level (0,0)) and
  `exrheader` (reports `ripmap`); our decoder is additionally pinned
  against an `exrmaketiled -r` reference file — see
  `tests/ripmap_encoder_validation.rs`.
- Round-92 multi-part deep scanline READ. New public API:
  `parse_exr_deep_multipart`, `DeepScanlinePart`. Walks files with
  version-field bits `0x1800` (multipart + non_image) set; per-part
  `type = "deepscanline"` + `name = "<partName>"` + `chunkCount` +
  `maxSamplesPerPixel` + `version=1`. Chunks read via a linear scan
  with `i32 part_number` prefix on each record followed by the
  standard deep chunk body (`i32 Y, u64 packed_table, u64 packed_data,
  u64 unpacked_data, table_bytes, data_bytes`). Compression NONE /
  RLE / ZIPS — `ZIP_COMPRESSION` continues to be rejected for deep
  data per the reference `exrinfo` convention. The flat
  `parse_exr_multipart` now explicitly rejects deep parts with a
  message pointing at the new entry. Multi-part deep WRITE remains a
  followup. Cross-validated against `exrmultipart -combine`-built
  fixtures with two-part (ZIPS + NONE), three-part (ZIPS + NONE +
  RLE), and many-chunk (12×10 ZIPS) layouts — see
  `tests/deep_validation.rs`.
- Round-78 `MIPMAP_LEVELS` tiled-output encoder. New public API:
  `encode_exr_tiled_rgba_float_mipmap_box_filter`, `encode_exr_tiled_mipmap`,
  `build_box_filter_pyramid`, `mipmap_level_count_round_down`, plus the
  `MipmapLevel` struct. Writes single-part tiled EXR files with
  `tiledesc.level_mode = 1` (MIPMAP_LEVELS, ROUND_DOWN), full-pyramid
  chunk count, and tile chunks emitted in the spec's iteration order
  (levels 0..N-1, INCREASING_Y row-major within each level, `lvlx ==
  lvly == level` per the OpenEXR Technical Introduction). Supports
  NONE / ZIP / ZIPS / RLE compression. Cross-validated against
  `exrmetrics --convert -z none` (which decodes our pyramid back to an
  uncompressed scanline file pixel-exactly at level 0) and `exrheader`
  (which reports the file as tiled mipmap). See
  `tests/mipmap_encoder_validation.rs`. The `build_box_filter_pyramid`
  helper synthesises a ROUND_DOWN 2×2 box-filter pyramid for callers
  who don't need to control filtering; callers needing custom filtering
  build the `Vec<MipmapLevel>` themselves and call `encode_exr_tiled_mipmap`.
- Round-73 sub-sampled channel **encoder**. `encode_exr_scanline` and
  `encode_exr_multipart` now honour `xSampling != 1` / `ySampling != 1`
  per the OpenEXR spec, matching the per-line "channels whose
  ySampling divides this row contribute samples; each channel writes
  sub-sampled width samples" rule the decoder already uses. The
  earlier explicit "(sub-sampled encode is round 3; decode supports
  it)" rejection is gone. Cross-validated against
  `exrmetrics --convert -z none` on a 4:2:0-style chroma layout
  (Y at 1×1, U/V at 2×2) — see `tests/subsampled_encoder.rs`.
- Round-73 deep-scanline read + write scaffold. New public API:
  `parse_exr_deep_scanline`, `encode_exr_deep_scanline`, `DeepExrImage`,
  `DeepScanlineInput`. Single-part deep files (version-field bit 11,
  `type = "deepscanline"`, required `chunkCount` + `maxSamplesPerPixel`
  + `version` attributes) round-trip through both our reader and the
  reference `exrmetrics --convert -z none` pipeline. The pixel offset
  table (cumulative-inclusive `int` per column) plus non-interleaved
  per-channel sample data layout follows the OpenEXR File Layout
  page §Deep scanline part verbatim. Compression set: `NONE` / `RLE` /
  `ZIPS`. `ZIP_COMPRESSION` is intentionally rejected because the
  reference `exrinfo` returns `EXR_ERR_INVALID_ATTR: Invalid compression
  for deep data` on deep ZIP files — the spec page lists ZIP but the
  reference disagrees, and we side with the reference. Validated via
  `exrheader` + `exrinfo` + `exrmetrics --convert` in
  `tests/deep_validation.rs`.

### Changed

- Lib top-level docs updated to describe the round-73 surface and to
  note B44 / Pxr24 cannot be implemented from the the public OpenEXR
  documentation alone (algorithm sketched in the Technical
  Introduction but exact byte layout is left to the reference source,
  which is off-limits).

## [0.0.2](https://github.com/OxideAV/oxideav-openexr/compare/v0.0.1...v0.0.2) - 2026-05-07

### Other

- round 40: tiled-output encoder + multipart-output encoder
- drop stale REGISTRARS / with_all_features intra-doc links
- drop dead `linkme` dep
- re-export __oxideav_entry from registry sub-module
- round 3: multi-level tiled, multi-part, RLE sign-convention fix
- round 2: RLE/ZIPS, tiled (read), UINT, sub-sampled chroma + spec predictor fix

### Added

- Round-40 tiled-output encoder (`encode_exr_tiled_rgba_float_with`,
  `encode_exr_tiled`) — single-part `ONE_LEVEL` tiled files with
  NONE / ZIP / ZIPS / RLE compression. Sets the version-field
  `single_tile` bit, emits `tiles` (tiledesc) + `chunkCount` + `type`
  attributes, builds the tile offset table in INCREASING_Y row-major
  order, and writes per-tile `tx | ty | lvlx | lvly | size | payload`
  chunks. Edge tiles (right column / bottom row partial tiles)
  validated against `exrmetrics --convert -z none`.
- Round-40 multipart-output encoder (`encode_exr_multipart`,
  `encode_exr_multipart_rgba_float_with`, `MultipartScanlinePart`) —
  multipart files with one or more independent scanline parts. Sets
  the version-field `multipart` bit, emits per-part headers (each with
  required `name` / `type=scanlineimage` / `chunkCount` attributes plus
  the standard required attributes) terminated by a double NUL, then
  per-part offset tables, then chunks each prefixed with the
  `part_number` integer. Supports NONE / ZIP / ZIPS / RLE per part.
  Verified via `parse_exr_multipart` self-roundtrip and via the
  `exrmultipart -separate` reference binary.
- New integration suite `tests/round40_encoder_validation.rs` —
  cross-validates tiled and multipart encoder output against
  `exrheader`, `exrmetrics`, and `exrmultipart -separate`. Auto-skips
  on hosts without the OpenEXR CLI tools.
- CI shim wired to the OxideAV org-level reusable workflows
  (`crate-ci.yml` + `crate-release.yml`) plus an inline
  `ci-standalone` job that builds + tests with `--no-default-features`.
- Round-2 compression coverage: `RLE` (byte-RLE on top of the spec's
  predictor + interleave preprocessing) and `ZIPS` (per-scanline
  zlib) — full encode + decode round-trip.
- `UINT` pixel type — parse + write (f32 view; bit-exact for values
  below 2^24).
- Sub-sampled channels (`xSampling != 1` or `ySampling != 1`) — decode
  side now produces per-channel f32 planes sized to each channel's
  effective sub-sampled dimensions. Encode side still requires 1×1.
- Tiled single-part EXR files (`single_tile` bit, `ONE_LEVEL` mode) —
  decode side handles per-tile `Y(i32) | size(i32)`-equivalent chunk
  framing with `tx,ty,lvlx,lvly,size` headers and the same compression
  pipeline as scanline blocks. Multi-resolution `MIPMAP_LEVELS` /
  `RIPMAP_LEVELS` deferred to round 3.
- Cross-validation tests against the `exrmetrics --convert -z none` and
  `exrmaketiled` reference binaries (auto-skip when the OpenEXR CLI
  tools are missing).
- Round-3: multi-level tiled read — `parse_exr` now handles
  `MIPMAP_LEVELS` and `RIPMAP_LEVELS` tiled files; the full-resolution
  level (lvlx=0, lvly=0) is decoded, reduction levels are skipped.
  Offset table is correctly sized via `compute_total_tiles`.
- Round-3: multi-part EXR read — `parse_exr_multipart` decodes files
  with version-field bit 12 set; it parses per-part headers, skips the
  (possibly zero-filled) concatenated offset tables, and routes chunks
  by embedded part number via sequential scan.
- Public helpers `mipmap_level_count` and `mipmap_level_dim` for
  ROUND_DOWN / ROUND_UP level-dimension arithmetic.
- `parse_multipart_headers` (public) for callers that only need header
  metadata from multi-part files.
- Integration tests in `tests/multilevel_validation.rs`: mipmap (ZIP /
  ZIPS / RLE / NONE / PIZ / B44 / B44A) and ripmap (ZIP / RLE) via
  `exrmaketiled`; multi-part via `exrmultipart`; unit tests for the
  level-count / level-dim helpers (all auto-skip if tools absent).

### Fixed

- ZIP / ZIPS / RLE byte predictor previously used the naive
  `out[i] = raw[i] - raw[i-1]` form. The OpenEXR spec mandates the
  centred form `out[i] = (raw[i] - raw[i-1] + 128) & 0xFF` (decoder
  inverse `raw[i] = (in[i] + raw[i-1] - 128) & 0xFF`). Self-roundtrip
  worked but the bytes were not actually spec-compliant; external
  decoders saw garbage. Fixed and validated against `exrmetrics`.
- RLE control-byte sign convention was inverted relative to the OpenEXR
  reference implementation. The spec documentation is ambiguous, but
  empirical validation against `exrmetrics` and `exrmaketiled` output
  confirms: `c >= 0` = repeat `(c+1)` times; `c < 0` = literal `(-c)`
  bytes. The previous implementation had these backwards, producing
  correct self-roundtrips but failing to decode external RLE files.

### Changed

- `parse_exr` now also handles single-part tiled files (header parser
  no longer rejects the `single_tile` flag bit). The crate-level
  `parse_exr` doc updated accordingly.

## [0.0.1] - 2026-05-05

### Added

- Initial release: pure-Rust OpenEXR scanline reader/writer, clean-room
  from the OpenEXR file format spec.
- Magic + version field (format-version 2, no flag bits).
- Attribute table parser/encoder with typed values for the eight
  required attributes.
- Channel list (`chlist`) parser/encoder for `HALF` and `FLOAT` pixel
  types.
- Compression: `NO_COMPRESSION` and `ZIP` (16 scanlines per block, zlib
  via `flate2` with the spec's interleave + predictor transforms).
- IEEE 754-2008 binary16 (`half`) <-> `f32` codec — round-trips every
  representable pattern (65536 cases).
- Public standalone API: `parse_exr`, `encode_exr_scanline_rgba_float`,
  `encode_exr_scanline_rgba_float_with`, `encode_exr_scanline`.
- Default-on `registry` Cargo feature wires the codec into
  `oxideav-core` via the framework `Decoder`/`Encoder` trait surface
  and registers the `.exr` extension.
- Auto-registration into `oxideav_core::REGISTRARS` via the
  `oxideav_core::register!` macro (linkme distributed slice).

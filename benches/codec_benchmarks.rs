//! Criterion benchmarks for the scanline codec paths (round 385).
//!
//! Measures decode (`parse_exr`) and encode (`encode_exr_scanline`)
//! throughput on a 256×256 four-channel (A,B,G,R) image across every
//! supported compression scheme, for both HALF and FLOAT pixel types,
//! plus the binary16 conversion primitives that sit on the HALF hot
//! path. Throughput is reported in raw interleaved pixel bytes so the
//! schemes are comparable.
//!
//! Run with:
//! ```sh
//! CARGO_TARGET_DIR=/tmp/oxideav-openexr-bench cargo bench -p oxideav-openexr
//! ```

use criterion::{Criterion, Throughput, black_box, criterion_group, criterion_main};

use oxideav_openexr::{
    Attribute, AttributeValue, BT709_CHROMATICITIES, Box2i, Channel, ChromaPlane, Compression,
    LineOrder, PixelType, encode_exr_scanline, luma_chroma_to_rgb, luminance_weights, parse_exr,
    rgb_to_luma_chroma,
};

const W: u32 = 256;
const H: u32 = 256;

fn channels(pt: PixelType) -> Vec<Channel> {
    ["A", "B", "G", "R"]
        .iter()
        .map(|n| Channel::new(n.to_string(), pt, false, 1, 1))
        .collect()
}

fn attrs(w: u32, h: u32, chs: &[Channel], compression: Compression) -> Vec<Attribute> {
    let win = Box2i {
        x_min: 0,
        y_min: 0,
        x_max: (w - 1) as i32,
        y_max: (h - 1) as i32,
    };
    vec![
        Attribute::new(
            "channels".to_string(),
            AttributeValue::Channels(chs.to_vec()),
        ),
        Attribute::new(
            "compression".to_string(),
            AttributeValue::Compression(compression),
        ),
        Attribute::new("dataWindow".to_string(), AttributeValue::Box2i(win)),
        Attribute::new("displayWindow".to_string(), AttributeValue::Box2i(win)),
        Attribute::new(
            "lineOrder".to_string(),
            AttributeValue::LineOrder(LineOrder::IncreasingY),
        ),
        Attribute::new("pixelAspectRatio".to_string(), AttributeValue::Float(1.0)),
        Attribute::new(
            "screenWindowCenter".to_string(),
            AttributeValue::V2f(0.0, 0.0),
        ),
        Attribute::new("screenWindowWidth".to_string(), AttributeValue::Float(1.0)),
    ]
}

/// Deterministic photographic-ish planes: smooth gradients with a bit
/// of structure so ZIP/RLE see realistic (compressible but not flat)
/// data and B44's shift search does real work.
fn make_planes(w: u32, h: u32) -> Vec<Vec<f32>> {
    let mut planes = Vec::with_capacity(4);
    for c in 0..4usize {
        let mut p = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let v = match c {
                    0 => 1.0,                                            // A: opaque
                    1 => 0.25 + 4.0 * fx * fy,                           // B
                    2 => 0.5 + 2.0 * (1.0 - fx) + ((x / 16) % 2) as f32, // G: blocky
                    _ => 8.0 * fy + 0.125 * ((x % 7) as f32),            // R: stripes
                };
                p.push(v);
            }
        }
        planes.push(p);
    }
    planes
}

fn encode_with(compression: Compression, pt: PixelType, planes: &[Vec<f32>]) -> Vec<u8> {
    let chs = channels(pt);
    let refs: Vec<&[f32]> = planes.iter().map(|v| v.as_slice()).collect();
    encode_exr_scanline(
        W,
        H,
        &chs,
        &refs,
        compression,
        attrs(W, H, &chs, compression),
    )
    .unwrap()
}

fn schemes() -> Vec<(&'static str, Compression)> {
    vec![
        ("none", Compression::None),
        ("rle", Compression::Rle),
        ("zips", Compression::Zips),
        ("zip", Compression::Zip),
        ("pxr24", Compression::Pxr24),
        ("piz", Compression::Piz),
        ("b44", Compression::B44),
        ("b44a", Compression::B44a),
        ("dwaa", Compression::Dwaa),
        ("dwab", Compression::Dwab),
    ]
}

fn bench_decode(c: &mut Criterion) {
    let planes = make_planes(W, H);
    for (pt_name, pt) in [("half", PixelType::Half), ("float", PixelType::Float)] {
        let mut group = c.benchmark_group(format!("decode_{pt_name}"));
        let raw_bytes = (W * H) as u64 * 4 * pt.bytes_per_sample() as u64;
        group.throughput(Throughput::Bytes(raw_bytes));
        for (name, scheme) in schemes() {
            let bytes = encode_with(scheme, pt, &planes);
            group.bench_function(name, |b| {
                b.iter(|| parse_exr(black_box(&bytes)).unwrap());
            });
        }
        group.finish();
    }
}

fn bench_encode(c: &mut Criterion) {
    let planes = make_planes(W, H);
    for (pt_name, pt) in [("half", PixelType::Half), ("float", PixelType::Float)] {
        let mut group = c.benchmark_group(format!("encode_{pt_name}"));
        let raw_bytes = (W * H) as u64 * 4 * pt.bytes_per_sample() as u64;
        group.throughput(Throughput::Bytes(raw_bytes));
        for (name, scheme) in schemes() {
            group.bench_function(name, |b| {
                b.iter(|| black_box(encode_with(scheme, pt, black_box(&planes))));
            });
        }
        group.finish();
    }
}

fn bench_half_primitives(c: &mut Criterion) {
    // The binary16 conversions sit on every HALF sample both ways.
    let codes: Vec<u16> = (0..=u16::MAX).collect();
    let floats: Vec<f32> = codes
        .iter()
        .map(|&h| oxideav_openexr::half::half_to_f32(h))
        .collect();

    let mut group = c.benchmark_group("half");
    group.throughput(Throughput::Elements(codes.len() as u64));
    group.bench_function("half_to_f32_all_codes", |b| {
        b.iter(|| {
            let mut acc = 0f32;
            for &h in &codes {
                acc += oxideav_openexr::half::half_to_f32(black_box(h));
            }
            black_box(acc)
        });
    });
    group.bench_function("f32_to_half_all_codes", |b| {
        b.iter(|| {
            let mut acc = 0u32;
            for &f in &floats {
                acc = acc.wrapping_add(u32::from(oxideav_openexr::half::f32_to_half(black_box(f))));
            }
            black_box(acc)
        });
    });
    group.finish();
}

fn bench_decode_tiled(c: &mut Criterion) {
    // Tiled ONE_LEVEL decode (64×64 tiles): exercises the tile scatter
    // path, which is distinct from the scanline block scatter.
    let planes = make_planes(W, H);
    for (pt_name, pt) in [("half", PixelType::Half), ("float", PixelType::Float)] {
        let mut group = c.benchmark_group(format!("decode_tiled_{pt_name}"));
        let raw_bytes = (W * H) as u64 * 4 * pt.bytes_per_sample() as u64;
        group.throughput(Throughput::Bytes(raw_bytes));
        for (name, scheme) in schemes() {
            let chs = channels(pt);
            let refs: Vec<&[f32]> = planes.iter().map(|v| v.as_slice()).collect();
            let bytes =
                oxideav_openexr::encode_exr_tiled(W, H, &chs, &refs, scheme, 64, 64).unwrap();
            group.bench_function(name, |b| {
                b.iter(|| parse_exr(black_box(&bytes)).unwrap());
            });
        }
        group.finish();
    }
}

fn bench_selective(c: &mut Criterion) {
    use oxideav_openexr::{
        EncodeOptions, ExrImage, ExrPixelFormat, FlatReader, LevelMode, encode, parse_exr_region,
        parse_exr_tiled_level, parse_exr_tiled_multilevel,
    };

    let mut group = c.benchmark_group("selective_zip");
    let image = ExrImage::from_f32(
        W,
        H,
        ExrPixelFormat::RgbaF32Le,
        &(0..W * H * 4)
            .map(|i| (i % 251) as f32 / 256.0)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let options = EncodeOptions::default().with_compression(Compression::Zip);
    let scan = encode(&image, &options).unwrap();
    let mip = encode(
        &image,
        &options.with_tile_size(32).with_levels(LevelMode::Mipmap),
    )
    .unwrap();
    let region = Box2i {
        x_min: 71,
        y_min: 97,
        x_max: 134,
        y_max: 160,
    };
    for (name, bytes) in [("scanline", &scan), ("tiled", &mip)] {
        let reader = FlatReader::new(bytes).unwrap();
        group.bench_function(format!("{name}_full"), |b| {
            b.iter(|| parse_exr(black_box(bytes)).unwrap())
        });
        group.bench_function(format!("{name}_region"), |b| {
            b.iter(|| parse_exr_region(black_box(bytes), region).unwrap())
        });
        group.bench_function(format!("{name}_reused_index"), |b| {
            b.iter(|| reader.read_region(black_box(region)).unwrap())
        });
    }
    group.bench_function("pyramid", |b| {
        b.iter(|| parse_exr_tiled_multilevel(black_box(&mip)).unwrap())
    });
    group.bench_function("level_2", |b| {
        b.iter(|| parse_exr_tiled_level(black_box(&mip), 2, 2).unwrap())
    });
    group.finish();
}

fn bench_luma_chroma(c: &mut Criterion) {
    // The Y RY BY colour path alone (no container): 2×2 reconstruction +
    // conversion + saturation limiting, and the writer's conversion +
    // decimation + mantissa rounding.
    let (w, h) = (W, H);
    let n = (w * h) as usize;
    let rgb: Vec<Vec<f32>> = (0..3)
        .map(|c| {
            (0..n)
                .map(|i| 0.1 + ((i * (7 + 3 * c)) % 97) as f32 / 120.0)
                .collect()
        })
        .collect();
    let wts = luminance_weights(&BT709_CHROMATICITIES);
    let yc = rgb_to_luma_chroma(w, h, [&rgb[0], &rgb[1], &rgb[2]], wts, (2, 2)).unwrap();
    let mut group = c.benchmark_group("luma_chroma");
    group.throughput(Throughput::Elements(n as u64));
    group.bench_function("decode_2x2", |b| {
        b.iter(|| {
            luma_chroma_to_rgb(
                w,
                h,
                black_box(&yc.y),
                ChromaPlane::new(&yc.ry, 2, 2),
                ChromaPlane::new(&yc.by, 2, 2),
                wts,
            )
            .unwrap()
        })
    });
    group.bench_function("encode_2x2", |b| {
        b.iter(|| {
            rgb_to_luma_chroma(w, h, [black_box(&rgb[0]), &rgb[1], &rgb[2]], wts, (2, 2)).unwrap()
        })
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_luma_chroma,
    bench_selective,
    bench_decode,
    bench_decode_tiled,
    bench_encode,
    bench_half_primitives
);
criterion_main!(benches);

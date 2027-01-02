//! Selective reads must agree with the complete decoder, including
//! files whose chunk table had to be rebuilt.
use oxideav_openexr::{
    AttributeValue, Box2i, Compression, EncodeOptions, ExrImage, ExrPart, ExrPixelFormat,
    FileLayout, FlatReader, LevelMode, LineOrder, PixelType, encode, parse_exr, parse_exr_region,
    parse_exr_tiled_level, parse_exr_tiled_multilevel, with_threads,
};

const SCHEMES: [Compression; 10] = [
    Compression::None,
    Compression::Rle,
    Compression::Zip,
    Compression::Zips,
    Compression::Piz,
    Compression::Pxr24,
    Compression::B44,
    Compression::B44a,
    Compression::Dwaa,
    Compression::Dwab,
];

fn sample(w: u32, h: u32, options: EncodeOptions) -> Vec<u8> {
    let samples: Vec<f32> = (0..w * h * 3).map(|i| (i % 19) as f32 / 32.0).collect();
    let image = ExrImage::from_f32(w, h, ExrPixelFormat::RgbF32Le, &samples).unwrap();
    encode(&image, &options.with_pixel_type(PixelType::Half)).unwrap()
}

fn tile(mode: LevelMode, codec: Compression) -> EncodeOptions {
    EncodeOptions::default()
        .with_compression(codec)
        .with_tile_size(16)
        .with_levels(mode)
}

#[test]
fn one_level_at_a_time_matches_the_complete_pyramid() {
    for mode in [LevelMode::One, LevelMode::Mipmap, LevelMode::Ripmap] {
        for codec in SCHEMES {
            let bytes = sample(35, 23, tile(mode, codec));
            let full = parse_exr_tiled_multilevel(&bytes).unwrap();
            let reader = FlatReader::new(&bytes).unwrap();
            assert_eq!(reader.data_window(), full.data_window);
            assert_eq!(reader.channels(), full.channels);
            assert_eq!(reader.attributes(), parse_exr(&bytes).unwrap().attributes);
            assert_eq!(reader.tiled_levels().count(), full.levels.len());
            for ((lx, ly), expected) in reader.tiled_levels().zip(full.levels) {
                assert_eq!((lx, ly), (expected.level_x, expected.level_y));
                let actual = with_threads(3, || reader.read_level(lx, ly)).unwrap();
                assert_eq!(
                    (actual.width, actual.height),
                    (expected.width, expected.height)
                );
                assert_eq!(
                    actual.planes, expected.planes,
                    "{mode:?} {codec:?} ({lx},{ly})"
                );
            }
            assert!(reader.read_level(u32::MAX, 0).is_err());
            if mode != LevelMode::Ripmap {
                assert!(reader.read_level(0, 1).is_err());
            }
        }
    }
}

#[test]
fn scanlines_and_tiled_levels_use_rebuilt_offsets() {
    for opts in [
        EncodeOptions::default(),
        tile(LevelMode::One, Compression::Zip),
        tile(LevelMode::Ripmap, Compression::Zips),
    ] {
        let mut bytes = sample(47, 65, opts.with_line_order(LineOrder::DecreasingY));
        let base = parse_exr(&bytes).unwrap();
        let layout = FileLayout::read(&bytes).unwrap();
        let pyramid = if layout.parts[0].kind.is_tiled() {
            Some(parse_exr_tiled_multilevel(&bytes).unwrap())
        } else {
            None
        };
        bytes[layout.tables_start..layout.tables_end].fill(0);
        assert!(layout.chunks(&bytes).unwrap().rebuilt);
        assert_eq!(parse_exr(&bytes).unwrap(), base);
        let reader = FlatReader::new(&bytes).unwrap();
        if let Some(pyramid) = pyramid {
            let rebuilt = parse_exr_tiled_multilevel(&bytes).unwrap();
            for (level, again) in pyramid.levels.iter().zip(rebuilt.levels) {
                assert_eq!(level.planes, again.planes);
                assert_eq!(
                    reader
                        .read_level(level.level_x, level.level_y)
                        .unwrap()
                        .planes,
                    level.planes
                );
            }
        } else {
            assert_eq!(reader.tiled_levels().count(), 0);
            assert!(reader.read_level(0, 0).is_err());
        }
    }
}

#[test]
fn small_preview_does_not_inflate_full_resolution() {
    let mut bytes = sample(65, 49, tile(LevelMode::Mipmap, Compression::Zip));
    let expected = parse_exr_tiled_level(&bytes, 2, 2).unwrap();
    let map = FileLayout::read(&bytes).unwrap().chunks(&bytes).unwrap();
    let first = map.parts[0][0].clone();
    assert_eq!(&bytes[first.start + 8..first.start + 16], &[0; 8]);
    bytes[first.start + 20..first.end].fill(0);
    assert!(parse_exr(&bytes).is_err());
    assert!(parse_exr_tiled_multilevel(&bytes).is_err());
    let actual = parse_exr_tiled_level(&bytes, 2, 2).unwrap();
    assert_eq!(actual.planes, expected.planes);
}

#[test]
fn table_order_is_independent_of_storage_order_but_coordinates_must_be_unique() {
    for options in [
        EncodeOptions::default(),
        tile(LevelMode::Ripmap, Compression::Zip),
    ] {
        let mut bytes = sample(35, 81, options);
        let reference = parse_exr(&bytes).unwrap();
        let layout = FileLayout::read(&bytes).unwrap();
        let table = &mut bytes[layout.tables_start..layout.tables_end];
        table.rotate_right(16);
        assert_eq!(parse_exr(&bytes).unwrap(), reference);
        let table = &mut bytes[layout.tables_start..layout.tables_end];
        table.copy_within(8..16, 0);
        assert!(FlatReader::new(&bytes).is_err());
    }
}

fn assert_crop(image: &ExrPart, crop: &ExrPart, window: Box2i) {
    assert_eq!(crop.data_window, window);
    assert_eq!(crop.display_window, image.display_window);
    assert_eq!(crop.channels, image.channels);
    let x = window.x_min.abs_diff(image.data_window.x_min) as usize;
    let y = window.y_min.abs_diff(image.data_window.y_min) as usize;
    assert!(
        crop.attributes
            .iter()
            .any(|a| a.name == "dataWindow" && a.value == AttributeValue::Box2i(window))
    );
    for (full, part) in image.planes.iter().zip(&crop.planes) {
        assert_eq!(full.name, part.name);
        assert_eq!(
            part.samples.len(),
            (window.width() * window.height()) as usize
        );
        for (i, row) in part
            .samples
            .chunks_exact(window.width() as usize)
            .enumerate()
        {
            let at = (y + i) * image.width() as usize + x;
            assert_eq!(row, &full.samples[at..at + row.len()]);
        }
    }
}

#[test]
fn windows_match_reference_crops_across_tiles_and_scanline_chunks() {
    for codec in SCHEMES {
        for opts in [
            EncodeOptions::default()
                .with_compression(codec)
                .with_line_order(LineOrder::DecreasingY),
            tile(LevelMode::Mipmap, codec),
        ] {
            let bytes = sample(39, 269, opts);
            let reader = FlatReader::new(&bytes).unwrap();
            let full = parse_exr(&bytes).unwrap();
            for (x_min, y_min, x_max, y_max) in [
                (0, 0, 0, 0),
                (2, 5, 29, 141),
                (14, 231, 38, 268),
                (38, 268, 38, 268),
            ] {
                let window = Box2i {
                    x_min,
                    y_min,
                    x_max,
                    y_max,
                };
                let crop = reader.read_region(window).unwrap();
                assert_crop(&full, &crop, window);
            }
            assert_eq!(reader.read_region(reader.data_window()).unwrap(), full);
        }
    }
}

#[test]
fn file_coordinates_and_bounds() {
    let window = Box2i {
        x_min: -46,
        y_min: -18,
        x_max: 8,
        y_max: 39,
    };
    let values: Vec<_> = (0..55 * 58).map(|i| i as f32).collect();
    let image = ExrImage::from_f32(55, 58, ExrPixelFormat::GrayF32Le, &values)
        .unwrap()
        .with_data_window(window)
        .unwrap();
    for size in [0, 16] {
        let bytes = encode(
            &image,
            &EncodeOptions::default()
                .with_tile_size(size)
                .with_pixel_type(PixelType::Float),
        )
        .unwrap();
        let image = parse_exr(&bytes).unwrap();
        assert_eq!(image.data_window, window);
        let bounds = Box2i {
            x_min: -45,
            y_min: -2,
            x_max: 1,
            y_max: 14,
        };
        let crop = parse_exr_region(&bytes, bounds).unwrap();
        assert_crop(&image, &crop, bounds);
        for invalid in [
            Box2i {
                x_min: i32::MIN,
                ..bounds
            },
            Box2i {
                y_max: 40,
                ..bounds
            },
            Box2i { x_min: 2, ..bounds },
            Box2i {
                y_max: -3,
                ..bounds
            },
        ] {
            assert!(parse_exr_region(&bytes, invalid).is_err());
        }
    }
}

#[test]
fn skips_corrupt_compressed_payloads_outside_the_window() {
    for size in [0, 16] {
        let mut bytes = sample(
            65,
            57,
            EncodeOptions::default()
                .with_tile_size(size)
                .with_compression(Compression::Zip),
        );
        let full = parse_exr(&bytes).unwrap();
        let map = FileLayout::read(&bytes).unwrap().chunks(&bytes).unwrap();
        let first = &map.parts[0][0];
        let header = if size == 0 { 8 } else { 20 };
        bytes[first.start + header..first.end].fill(0);
        let reader = FlatReader::new(&bytes).unwrap();
        let include = Box2i {
            x_min: 0,
            x_max: 20,
            y_min: 15,
            y_max: 17,
        };
        assert!(reader.read_region(include).is_err());
        let exclude = if size == 0 {
            Box2i {
                y_min: 16,
                ..include
            }
        } else {
            Box2i {
                x_min: 16,
                ..include
            }
        };
        assert_crop(&full, &reader.read_region(exclude).unwrap(), exclude);
    }
}

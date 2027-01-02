//! Chunk-level decode entry points — one compressed scanline block in,
//! decoded planes out — for the coverage-guided fuzz harness and for
//! profiling. Not part of the supported API surface (hidden from
//! rustdoc / semver); the file-level readers are the public route.

use crate::decoder::{decode_scanline_block, sampled_rows, subsampled_dim};
use crate::error::{ExrError, Result};
use crate::part::ExrPlane;
use crate::piz::ChunkShape;
use crate::types::{Channel, Compression};

/// Native (uncompressed, interleaved) byte size of a scanline chunk
/// covering image rows `block_y0 .. block_y0 + lines_in_block` for the
/// sorted channel list, honouring each channel's sampling.
pub fn native_chunk_size(
    sorted_channels: &[Channel],
    width: u32,
    block_y0: u32,
    lines_in_block: usize,
) -> usize {
    let mut total = 0usize;
    for ch in sorted_channels {
        let ys = ch.y_sampling.max(1) as u32;
        let rows = sampled_rows(block_y0, lines_in_block, ys);
        let pw = subsampled_dim(width, ch.x_sampling.max(1) as u32) as usize;
        total += rows * pw * ch.pixel_type.bytes_per_sample();
    }
    total
}

/// Decode one scanline chunk `payload` written with `compression` for
/// the given shape, returning one plane per channel sized for an image
/// of `block_y0 + lines_in_block` rows (rows above the chunk stay
/// zero). Every byte slice yields `Ok` or `Err`; a panic is a bug.
pub fn decode_scanline_chunk(
    compression: Compression,
    payload: &[u8],
    sorted_channels: &[Channel],
    width: u32,
    block_y0: u32,
    lines_in_block: usize,
) -> Result<Vec<ExrPlane>> {
    for ch in sorted_channels {
        if ch.x_sampling <= 0 || ch.y_sampling <= 0 {
            return Err(ExrError::invalid(format!(
                "channel '{}' has non-positive sampling",
                ch.name
            )));
        }
    }
    let height = u32::try_from(lines_in_block)
        .ok()
        .and_then(|lines| block_y0.checked_add(lines))
        .ok_or_else(|| ExrError::invalid("chunk height out of range".to_string()))?;
    let mut planes: Vec<ExrPlane> = sorted_channels
        .iter()
        .map(|ch| {
            let pw = subsampled_dim(width, ch.x_sampling as u32) as usize;
            let ph = subsampled_dim(height, ch.y_sampling as u32) as usize;
            ExrPlane {
                name: ch.name.clone(),
                samples: vec![0.0; pw * ph],
            }
        })
        .collect();
    decode_scanline_block(
        payload,
        &ChunkShape {
            sorted_channels,
            width,
            block_y0,
            lines_in_block,
        },
        &mut planes,
        compression,
        0,
    )?;
    Ok(planes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        EncodeOptions, ExrImage, ExrPixelFormat, FileLayout, PixelType, encode, parse_exr,
    };

    #[test]
    fn chunk_reader_matches_file_reader_including_last_partial_block() {
        let (w, h) = (37, 291);
        let samples: Vec<f32> = (0..w * h * 3).map(|i| (i % 89) as f32 / 4.).collect();
        let image = ExrImage::from_f32(w, h, ExrPixelFormat::RgbF32Le, &samples).unwrap();
        for codec in [
            Compression::None,
            Compression::Rle,
            Compression::Zips,
            Compression::Zip,
            Compression::Pxr24,
            Compression::Piz,
            Compression::B44,
            Compression::B44a,
            Compression::Dwaa,
            Compression::Dwab,
        ] {
            let bytes = encode(
                &image,
                &EncodeOptions::default()
                    .with_pixel_type(PixelType::Half)
                    .with_compression(codec),
            )
            .unwrap();
            let part = parse_exr(&bytes).unwrap();
            let map = FileLayout::read(&bytes).unwrap().chunks(&bytes).unwrap();
            let span = codec.scanlines_per_block();
            for range in &map.parts[0] {
                let block = &bytes[range.clone()];
                let y = u32::from_le_bytes(block[..4].try_into().unwrap());
                let n = span.min(h - y);
                let planes =
                    decode_scanline_chunk(codec, &block[8..], &part.channels, w, y, n as usize)
                        .unwrap();
                for (decoded, full) in planes.iter().zip(&part.planes) {
                    let start = (y * w) as usize;
                    assert_eq!(decoded.name, full.name);
                    assert!(decoded.samples[..start].iter().all(|v| *v == 0.0));
                    assert_eq!(
                        &decoded.samples[start..],
                        &full.samples[start..((y + n) * w) as usize],
                        "{codec:?} row {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn sampled_chunk_size_counts_rows_from_the_next_sample() {
        let channels = [
            Channel::new("U".into(), PixelType::Half, false, 3, 7),
            Channel::new("Y".into(), PixelType::Float, false, 1, 1),
        ];
        for start in 0..21 {
            for lines in 0..=256 {
                let present = (start..start + lines).filter(|y| y % 7 == 0).count();
                assert_eq!(
                    native_chunk_size(&channels, 11, start, lines as usize),
                    4 * 2 * present + 11 * 4 * lines as usize
                );
            }
        }
        let raw = [0u8; 44];
        for codec in [Compression::None, Compression::Zip, Compression::B44a] {
            let planes = decode_scanline_chunk(codec, &raw, &channels, 11, 1, 1).unwrap();
            assert_eq!(planes[0].samples.len(), 4);
            assert_eq!(planes[1].samples.len(), 22);
        }
        assert!(decode_scanline_chunk(Compression::None, &raw, &channels, 11, 0, 1).is_err());
        assert!(decode_scanline_chunk(Compression::Zip, &[], &channels, 11, u32::MAX, 2).is_err());
        let bad = [Channel::new("Y".into(), PixelType::Half, false, 0, 1)];
        assert!(decode_scanline_chunk(Compression::None, &[], &bad, 11, 1, 1).is_err());
    }
}

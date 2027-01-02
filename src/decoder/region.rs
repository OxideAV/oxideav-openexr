//! Rectangular reads from the sorted single-part chunk index.

use super::{ChunkShape, FlatReader, flat_bytes, unpack_samples};
use crate::b44::{B44ChannelExtent, B44Plane, decode_b44_chunk};
use crate::chunk_api::native_chunk_size;
use crate::error::{ExrError, Result};
use crate::part::{ExrPart, ExrPlane};
use crate::types::{AttributeValue, Box2i, Compression};

/// Read a rectangle of a flat, single-part image. See
/// [`FlatReader::read_region`] for coordinates and sampling requirements.
pub fn parse_exr_region(bytes: &[u8], window: Box2i) -> Result<ExrPart> {
    FlatReader::new(bytes)?.read_region(window)
}

/// Half-open rectangle relative to the data window.
#[derive(Clone, Copy)]
struct Rect {
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
}

impl Rect {
    fn sampled(self, xs: u32, ys: u32) -> Self {
        Self {
            left: self.left.div_ceil(xs),
            right: self.right.div_ceil(xs),
            top: self.top.div_ceil(ys),
            bottom: self.bottom.div_ceil(ys),
        }
    }

    fn width(self) -> usize {
        (self.right - self.left) as usize
    }

    fn height(self) -> usize {
        (self.bottom - self.top) as usize
    }
}

impl FlatReader<'_> {
    /// Read an inclusive rectangle in file coordinates at full resolution.
    /// The rectangle must lie within the data window. Its top-left offset
    /// from that window must align with every channel's sampling grid.
    ///
    /// Only overlapping tiles or scanline blocks are decompressed. The
    /// returned part has the requested data window, the original display
    /// window and all channels at their native sampling.
    pub fn read_region(&self, window: Box2i) -> Result<ExrPart> {
        let full = self.data_window();
        if window.width() == 0
            || window.height() == 0
            || window.x_min < full.x_min
            || window.y_min < full.y_min
            || window.x_max > full.x_max
            || window.y_max > full.y_max
        {
            return Err(ExrError::invalid(
                "empty region or region outside the data window",
            ));
        }
        let left = window.x_min.abs_diff(full.x_min);
        let top = window.y_min.abs_diff(full.y_min);
        let region = Rect {
            left,
            top,
            right: left
                .checked_add(window.width())
                .ok_or_else(|| ExrError::invalid("region width overflow"))?,
            bottom: top
                .checked_add(window.height())
                .ok_or_else(|| ExrError::invalid("region height overflow"))?,
        };
        let mut planes = Vec::with_capacity(self.channels().len());
        for ch in self.channels() {
            let (xs, ys) = (ch.x_sampling as u32, ch.y_sampling as u32);
            if !left.is_multiple_of(xs) || !top.is_multiple_of(ys) {
                return Err(ExrError::invalid(format!(
                    "region origin misaligned for channel '{}'",
                    ch.name
                )));
            }
            let dst = region.sampled(xs, ys);
            planes.push(ExrPlane::new(
                ch.name.clone(),
                vec![0.; dst.width() * dst.height()],
            ));
        }

        // The first level starts at slot zero in every tiled layout.
        // A scanline block has the same geometry as a full-width tile.
        let (tw, th, header) = if self.part.kind.is_tiled() {
            let tiles = self.tiles()?;
            (tiles.x_size, tiles.y_size, 20)
        } else {
            (full.width(), self.req.compression.scanlines_per_block(), 8)
        };
        let columns = full.width().div_ceil(tw) as usize;
        for ty in region.top / th..region.bottom.div_ceil(th) {
            for tx in region.left / tw..region.right.div_ceil(tw) {
                let index = ty as usize * columns + tx as usize;
                let range = &self.chunks[index];
                let (x, y) = (tx * tw, ty * th);
                let block = Rect {
                    left: x,
                    top: y,
                    right: x.saturating_add(tw).min(full.width()),
                    bottom: y.saturating_add(th).min(full.height()),
                };
                self.copy_region_block(
                    &self.bytes[range.start + header..range.end],
                    index,
                    block,
                    region,
                    &mut planes,
                )?;
            }
        }
        let mut attributes = self.attributes().to_vec();
        for attr in &mut attributes {
            if attr.name == "dataWindow" {
                attr.value = AttributeValue::Box2i(window);
            }
        }
        Ok(ExrPart {
            data_window: window,
            display_window: self.req.display_window,
            line_order: self.req.line_order,
            compression: self.req.compression,
            pixel_aspect_ratio: self.req.pixel_aspect_ratio,
            screen_window_center: self.req.screen_window_center,
            screen_window_width: self.req.screen_window_width,
            channels: self.channels().to_vec(),
            planes,
            attributes,
        })
    }

    fn copy_region_block(
        &self,
        payload: &[u8],
        index: usize,
        block: Rect,
        region: Rect,
        planes: &mut [ExrPlane],
    ) -> Result<()> {
        let channels = self.channels();
        let shape = ChunkShape {
            sorted_channels: channels,
            width: block.width() as u32,
            block_y0: block.top,
            lines_in_block: block.height(),
        };
        let expected = native_chunk_size(channels, shape.width, block.top, block.height());
        let codec = self.req.compression;
        // Compressed B44 stores rows per channel. All other streams,
        // including the raw B44 fallback, interleave channels by row.
        let (bytes, planar) =
            if matches!(codec, Compression::B44 | Compression::B44a) && payload.len() != expected {
                let extents: Vec<_> = channels
                    .iter()
                    .map(|ch| {
                        let src = block.sampled(ch.x_sampling as u32, ch.y_sampling as u32);
                        B44ChannelExtent {
                            pw: src.width(),
                            ph: src.height(),
                        }
                    })
                    .collect();
                (
                    std::borrow::Cow::<[u8]>::Borrowed(&[]),
                    decode_b44_chunk(payload, channels, &extents)?,
                )
            } else {
                (
                    flat_bytes(payload, &shape, codec, expected, index)?,
                    Vec::new(),
                )
            };
        let mut native = bytes.as_ref();
        for y in block.top..block.bottom {
            for (i, ch) in channels.iter().enumerate() {
                let (xs, ys) = (ch.x_sampling as u32, ch.y_sampling as u32);
                if !y.is_multiple_of(ys) {
                    continue;
                }
                let src = block.sampled(xs, ys);
                let stride = src.width() * ch.pixel_type.bytes_per_sample();
                let row = if planar.is_empty() {
                    let (row, tail) = native
                        .split_at_checked(stride)
                        .ok_or_else(|| ExrError::invalid("truncated region row"))?;
                    native = tail;
                    row
                } else {
                    &[]
                };
                if y < region.top || y >= region.bottom {
                    continue;
                }
                let dst = region.sampled(xs, ys);
                let x = src.left.max(dst.left);
                let count = (src.right.min(dst.right) - x) as usize;
                let at = (y / ys - dst.top) as usize * dst.width() + (x - dst.left) as usize;
                let out = &mut planes[i].samples[at..at + count];
                let first = (x - src.left) as usize;
                let row_offset = (y / ys - src.top) as usize * src.width();
                let (raw, start) = match planar.get(i) {
                    Some(B44Plane::Half(codes)) => {
                        let start = row_offset + first;
                        for (d, &code) in out.iter_mut().zip(&codes[start..start + count]) {
                            *d = crate::half::half_to_f32(code);
                        }
                        continue;
                    }
                    Some(B44Plane::Raw(data)) => (data.as_slice(), row_offset + first),
                    None => (row, first),
                };
                let bps = ch.pixel_type.bytes_per_sample();
                unpack_samples(out, &raw[start * bps..(start + count) * bps], ch.pixel_type);
            }
        }
        if !native.is_empty() {
            return Err(ExrError::invalid("unexpected trailing region bytes"));
        }
        Ok(())
    }
}

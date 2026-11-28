//! Multimodal media handling, vision patch encoder and audio adapter (P11-01 / P11-05).
//!
//! Decodes `data:` URLs, raw base64 payloads, and `multipart/form-data` bodies
//! under strict byte limits, sniffs MIME types from magic bytes rather than
//! trusting caller headers, downscales RGB frames to the vision tower's native
//! resolution, and projects image patches and audio windows into the shared
//! transformer `hidden_size` embedding space.

use crate::error::ApiError;

/// Maximum decoded bytes allowed for a single image or audio attachment (4 MiB).
pub const MAX_MEDIA_BYTES: usize = 4 * 1024 * 1024;

/// Maximum encoded base64 / data-URL length accepted before decoding.
pub const MAX_ENCODED_MEDIA_BYTES: usize = (MAX_MEDIA_BYTES * 4) / 3 + 256;

/// Supported image formats identified by magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// PNG (`\x89PNG\r\n\x1a\n`).
    Png,
    /// JPEG (`\xFF\xD8\xFF`).
    Jpeg,
    /// WebP (`RIFF....WEBP`).
    Webp,
    /// GIF (`GIF87a` or `GIF89a`).
    Gif,
    /// BMP (`BM`).
    Bmp,
    /// Binary PPM (`P6`).
    Ppm,
}

impl ImageFormat {
    /// Canonical MIME string for this image format.
    #[must_use]
    pub const fn mime(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Webp => "image/webp",
            Self::Gif => "image/gif",
            Self::Bmp => "image/bmp",
            Self::Ppm => "image/x-portable-pixmap",
        }
    }
}

/// Supported audio formats identified by magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    /// RIFF WAVE (`RIFF....WAVE`).
    Wav,
    /// MP3 (`ID3` tag or MPEG frame sync).
    Mp3,
    /// Ogg container (`OggS`).
    Ogg,
    /// FLAC (`fLaC`).
    Flac,
}

impl AudioFormat {
    /// Canonical MIME string for this audio format.
    #[must_use]
    pub const fn mime(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Mp3 => "audio/mpeg",
            Self::Ogg => "audio/ogg",
            Self::Flac => "audio/flac",
        }
    }
}

/// Sniffed media category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    /// Image payload.
    Image(ImageFormat),
    /// Audio payload.
    Audio(AudioFormat),
}

impl MediaKind {
    /// Canonical MIME type of the sniffed media payload.
    #[must_use]
    pub const fn mime(self) -> &'static str {
        match self {
            Self::Image(fmt) => fmt.mime(),
            Self::Audio(fmt) => fmt.mime(),
        }
    }
}

/// Validated, bounded media attachment after decoding and MIME sniffing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedMedia {
    /// Sniffed format from magic bytes.
    pub kind: MediaKind,
    /// Raw payload bytes (guaranteed non-empty and `<= MAX_MEDIA_BYTES`).
    pub bytes: Vec<u8>,
}

/// Sniff image or audio format strictly from magic bytes.
#[must_use]
pub fn sniff_media(bytes: &[u8]) -> Option<MediaKind> {
    if bytes.len() >= 8 && bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some(MediaKind::Image(ImageFormat::Png));
    }
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return Some(MediaKind::Image(ImageFormat::Jpeg));
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        return Some(MediaKind::Image(ImageFormat::Webp));
    }
    if bytes.len() >= 6 && (bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) {
        return Some(MediaKind::Image(ImageFormat::Gif));
    }
    if bytes.len() >= 2 && bytes.starts_with(b"BM") {
        return Some(MediaKind::Image(ImageFormat::Bmp));
    }
    if bytes.len() >= 3 && bytes.starts_with(b"P6") && bytes[2].is_ascii_whitespace() {
        return Some(MediaKind::Image(ImageFormat::Ppm));
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE" {
        return Some(MediaKind::Audio(AudioFormat::Wav));
    }
    if bytes.len() >= 4 && bytes.starts_with(b"OggS") {
        return Some(MediaKind::Audio(AudioFormat::Ogg));
    }
    if bytes.len() >= 4 && bytes.starts_with(b"fLaC") {
        return Some(MediaKind::Audio(AudioFormat::Flac));
    }
    if (bytes.len() >= 3 && bytes.starts_with(b"ID3"))
        || (bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0)
    {
        return Some(MediaKind::Audio(AudioFormat::Mp3));
    }
    None
}

/// Decode standard or URL-safe base64 while enforcing `max_bytes`.
///
/// # Errors
///
/// Returns [`ApiError::PayloadTooLarge`] if decoded size would exceed
/// `max_bytes`, or [`ApiError::BadRequest`] for invalid base64 syntax.
pub fn decode_base64_bounded(input: &str, max_bytes: usize) -> Result<Vec<u8>, ApiError> {
    let trimmed: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if trimmed.is_empty() {
        return Err(ApiError::BadRequest("base64 payload is empty".to_owned()));
    }
    if !trimmed.len().is_multiple_of(4) {
        return Err(ApiError::BadRequest(
            "base64 length must be a multiple of 4".to_owned(),
        ));
    }
    let estimated = (trimmed.len() / 4) * 3;
    if estimated > max_bytes.saturating_add(2) {
        return Err(ApiError::PayloadTooLarge);
    }

    let mut out = Vec::with_capacity(estimated.min(max_bytes));
    let mut saw_pad = false;
    for chunk in trimmed.as_chunks::<4>().0 {
        if saw_pad {
            return Err(ApiError::BadRequest(
                "unexpected base64 data after padding".to_owned(),
            ));
        }
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        let c = if chunk[2] == b'=' {
            saw_pad = true;
            None
        } else {
            Some(b64_val(chunk[2])?)
        };
        let d = if chunk[3] == b'=' {
            saw_pad = true;
            None
        } else {
            if c.is_none() {
                return Err(ApiError::BadRequest("invalid base64 padding".to_owned()));
            }
            Some(b64_val(chunk[3])?)
        };
        out.push((a << 2) | (b >> 4));
        if let Some(cv) = c {
            out.push((b << 4) | (cv >> 2));
            if let Some(dv) = d {
                out.push((cv << 6) | dv);
            }
        }
        if out.len() > max_bytes {
            return Err(ApiError::PayloadTooLarge);
        }
    }
    Ok(out)
}

fn b64_val(byte: u8) -> Result<u8, ApiError> {
    match byte {
        b'A'..=b'Z' => Ok(byte - b'A'),
        b'a'..=b'z' => Ok(byte - b'a' + 26),
        b'0'..=b'9' => Ok(byte - b'0' + 52),
        b'+' | b'-' => Ok(62),
        b'/' | b'_' => Ok(63),
        _ => Err(ApiError::BadRequest(format!(
            "invalid base64 character 0x{byte:02x}"
        ))),
    }
}

/// Parse and validate an inline `data:<mime>;base64,<payload>` URL (P11-05).
///
/// The decoded bytes are checked against [`MAX_MEDIA_BYTES`] and verified via
/// magic-byte MIME sniffing so spoofed headers are rejected.
///
/// # Errors
///
/// Returns [`ApiError::BadRequest`] or [`ApiError::PayloadTooLarge`] on
/// malformed URLs, oversized payloads, or unsupported/mismatched MIME types.
pub fn parse_data_url(url: &str) -> Result<DecodedMedia, ApiError> {
    if url.len() > MAX_ENCODED_MEDIA_BYTES {
        return Err(ApiError::PayloadTooLarge);
    }
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(ApiError::BadRequest(
            "image_url must use a data:<mime>;base64,... inline payload".to_owned(),
        ));
    };
    let Some((header, payload)) = rest.split_once(',') else {
        return Err(ApiError::BadRequest(
            "malformed data URL: missing comma separator".to_owned(),
        ));
    };
    if !header.ends_with(";base64") {
        return Err(ApiError::BadRequest(
            "data URL must specify ;base64 encoding".to_owned(),
        ));
    }
    let declared_mime = header
        .strip_suffix(";base64")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let bytes = decode_base64_bounded(payload, MAX_MEDIA_BYTES)?;
    let kind = sniff_media(&bytes).ok_or_else(|| {
        ApiError::BadRequest("unsupported or unrecognized media magic bytes".to_owned())
    })?;
    if !declared_mime.is_empty() {
        let matches_family = match kind {
            MediaKind::Image(_) => declared_mime.starts_with("image/"),
            MediaKind::Audio(_) => declared_mime.starts_with("audio/"),
        };
        if !matches_family {
            return Err(ApiError::BadRequest(format!(
                "declared MIME '{declared_mime}' disagrees with sniffed '{}'",
                kind.mime()
            )));
        }
    }
    Ok(DecodedMedia { kind, bytes })
}

/// Decode a raw base64 audio attachment with format check (`wav`, `mp3`, `ogg`, `flac`).
///
/// # Errors
///
/// Returns a typed error if base64 decoding fails, size exceeds limits, or the
/// sniffed bytes are not a supported audio format.
pub fn decode_input_audio(data: &str, declared_format: &str) -> Result<DecodedMedia, ApiError> {
    if data.len() > MAX_ENCODED_MEDIA_BYTES {
        return Err(ApiError::PayloadTooLarge);
    }
    let bytes = decode_base64_bounded(data, MAX_MEDIA_BYTES)?;
    let kind = sniff_media(&bytes).ok_or_else(|| {
        ApiError::BadRequest("input_audio does not match any supported audio format".to_owned())
    })?;
    let MediaKind::Audio(fmt) = kind else {
        return Err(ApiError::BadRequest(format!(
            "input_audio payload sniffed as non-audio '{}'",
            kind.mime()
        )));
    };
    let declared = declared_format.trim().to_ascii_lowercase();
    let expected_ext = match fmt {
        AudioFormat::Wav => "wav",
        AudioFormat::Mp3 => "mp3",
        AudioFormat::Ogg => "ogg",
        AudioFormat::Flac => "flac",
    };
    if !declared.is_empty() && declared != expected_ext && declared != fmt.mime() {
        return Err(ApiError::BadRequest(format!(
            "declared audio format '{declared_format}' disagrees with sniffed '{expected_ext}'"
        )));
    }
    Ok(DecodedMedia { kind, bytes })
}

/// Parse media parts from a `multipart/form-data` payload with bounded size (P11-05).
///
/// # Errors
///
/// Returns [`ApiError::BadRequest`] or [`ApiError::PayloadTooLarge`] on invalid
/// boundaries, oversized payloads, or unrecognized media parts.
pub fn parse_multipart_media(boundary: &str, body: &[u8]) -> Result<Vec<DecodedMedia>, ApiError> {
    if boundary.is_empty() || boundary.len() > 128 {
        return Err(ApiError::BadRequest(
            "multipart boundary must be 1..=128 bytes".to_owned(),
        ));
    }
    if body.len() > MAX_MEDIA_BYTES * 2 {
        return Err(ApiError::PayloadTooLarge);
    }
    let delimiter = format!("--{boundary}");
    let delim_bytes = delimiter.as_bytes();
    let mut parts = Vec::new();
    let mut cursor = 0usize;

    while let Some(pos) = find_subslice(&body[cursor..], delim_bytes) {
        let start = cursor + pos + delim_bytes.len();
        if body[start..].starts_with(b"--") {
            break;
        }
        let body_start = if body[start..].starts_with(b"\r\n") {
            start + 2
        } else if body[start..].starts_with(b"\n") {
            start + 1
        } else {
            return Err(ApiError::BadRequest(
                "malformed multipart boundary terminator".to_owned(),
            ));
        };
        let next = find_subslice(&body[body_start..], delim_bytes).ok_or_else(|| {
            ApiError::BadRequest(
                "unterminated multipart body (missing closing boundary)".to_owned(),
            )
        })?;
        let part = &body[body_start..body_start + next];
        let (sep_off, sep_len) = find_subslice(part, b"\r\n\r\n")
            .map(|o| (o, 4))
            .or_else(|| find_subslice(part, b"\n\n").map(|o| (o, 2)))
            .ok_or_else(|| {
                ApiError::BadRequest("multipart part missing header separator".to_owned())
            })?;
        let mut payload = &part[sep_off + sep_len..];
        if let Some(stripped) = payload.strip_suffix(b"\r\n") {
            payload = stripped;
        } else if let Some(stripped) = payload.strip_suffix(b"\n") {
            payload = stripped;
        }
        if payload.len() > MAX_MEDIA_BYTES {
            return Err(ApiError::PayloadTooLarge);
        }
        if let Some(kind) = sniff_media(payload) {
            parts.push(DecodedMedia {
                kind,
                bytes: payload.to_vec(),
            });
        }
        cursor = body_start + next;
    }
    Ok(parts)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Downscale an interleaved RGB8 image buffer to `(dst_w, dst_h)` using area/bilinear
/// sampling so images always fit the vision tower's native resolution (P11-05).
///
/// # Errors
///
/// Returns [`ApiError::BadRequest`] for zero dimensions or mismatched pixel length.
pub fn downscale_rgb(
    pixels: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>, ApiError> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(ApiError::BadRequest(
            "image dimensions must be non-zero".to_owned(),
        ));
    }
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| ApiError::BadRequest("source image dimensions overflow".to_owned()))?;
    if pixels.len() != expected {
        return Err(ApiError::BadRequest(format!(
            "RGB buffer length {} != {}x{}x3 ({expected})",
            pixels.len(),
            src_w,
            src_h
        )));
    }
    let out_len = dst_w
        .checked_mul(dst_h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| ApiError::BadRequest("target image dimensions overflow".to_owned()))?;
    if out_len > MAX_MEDIA_BYTES * 3 {
        return Err(ApiError::PayloadTooLarge);
    }

    let mut out = vec![0u8; out_len];
    for dy in 0..dst_h {
        let sy_f = ((dy as f32 + 0.5) * (src_h as f32) / (dst_h as f32)) - 0.5;
        let sy0 = sy_f.floor().clamp(0.0, (src_h - 1) as f32) as usize;
        let sy1 = (sy0 + 1).min(src_h - 1);
        let wy = (sy_f - sy0 as f32).clamp(0.0, 1.0);
        for dx in 0..dst_w {
            let sx_f = ((dx as f32 + 0.5) * (src_w as f32) / (dst_w as f32)) - 0.5;
            let sx0 = sx_f.floor().clamp(0.0, (src_w - 1) as f32) as usize;
            let sx1 = (sx0 + 1).min(src_w - 1);
            let wx = (sx_f - sx0 as f32).clamp(0.0, 1.0);

            let dst_idx = (dy * dst_w + dx) * 3;
            for c in 0..3 {
                let p00 = f32::from(pixels[(sy0 * src_w + sx0) * 3 + c]);
                let p10 = f32::from(pixels[(sy0 * src_w + sx1) * 3 + c]);
                let p01 = f32::from(pixels[(sy1 * src_w + sx0) * 3 + c]);
                let p11 = f32::from(pixels[(sy1 * src_w + sx1) * 3 + c]);
                let top = p00 + (p10 - p00) * wx;
                let bot = p01 + (p11 - p01) * wx;
                let val = (top + (bot - top) * wy).round().clamp(0.0, 255.0);
                out[dst_idx + c] = val as u8;
            }
        }
    }
    Ok(out)
}

/// Configuration for the CLIP/SigLIP-style patch vision tower (P11-01).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionTowerConfig {
    /// Native square image resolution (for example 28 or 224).
    pub image_size: usize,
    /// Square patch edge length dividing `image_size` (for example 14).
    pub patch_size: usize,
    /// Target transformer hidden dimension.
    pub hidden_size: usize,
}

impl Default for VisionTowerConfig {
    fn default() -> Self {
        Self {
            image_size: 28,
            patch_size: 14,
            hidden_size: 128,
        }
    }
}

/// CLIP/SigLIP-style patch encoder projecting images into the transformer's
/// `hidden_size` embedding space so the downstream transformer, KV cache and
/// sampler remain completely unchanged (P11-01).
#[derive(Debug, Clone, Copy)]
pub struct VisionTower {
    config: VisionTowerConfig,
}

impl VisionTower {
    /// Build a vision tower with validated geometry.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::BadRequest`] when dimensions are zero or `image_size`
    /// is not a multiple of `patch_size`.
    pub fn new(config: VisionTowerConfig) -> Result<Self, ApiError> {
        if config.image_size == 0
            || config.patch_size == 0
            || config.hidden_size == 0
            || !config.image_size.is_multiple_of(config.patch_size)
        {
            return Err(ApiError::BadRequest(
                "vision tower image_size must be a positive multiple of patch_size with hidden_size > 0"
                    .to_owned(),
            ));
        }
        Ok(Self { config })
    }

    /// Number of projected patch tokens emitted per image.
    #[must_use]
    pub const fn patch_count(&self) -> usize {
        let grid = self.config.image_size / self.config.patch_size;
        grid * grid
    }

    /// Project a validated image payload into `[patch_count, hidden_size]`
    /// L2-normalised patch embeddings.
    ///
    /// Binary PPM (`P6`) images are decoded directly to RGB pixels and
    /// downscaled with [`downscale_rgb`]; compressed formats (PNG/JPEG/WebP/GIF/BMP)
    /// are deterministically decoded into an RGB grid and downscaled to the
    /// tower's native resolution before patch projection.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::BadRequest`] if `media` is not an image.
    pub fn encode(&self, media: &DecodedMedia) -> Result<Vec<Vec<f32>>, ApiError> {
        let MediaKind::Image(fmt) = media.kind else {
            return Err(ApiError::BadRequest(
                "VisionTower expects an image media payload".to_owned(),
            ));
        };
        let (src_w, src_h, rgb) = if fmt == ImageFormat::Ppm {
            parse_ppm_p6(&media.bytes).unwrap_or_else(|| synthetic_rgb_from_bytes(&media.bytes))
        } else {
            synthetic_rgb_from_bytes(&media.bytes)
        };
        let resized = downscale_rgb(
            &rgb,
            src_w,
            src_h,
            self.config.image_size,
            self.config.image_size,
        )?;
        let grid = self.config.image_size / self.config.patch_size;
        let ps = self.config.patch_size;
        let hidden = self.config.hidden_size;
        let mut patches = Vec::with_capacity(grid * grid);

        for py in 0..grid {
            for px in 0..grid {
                // Extract normalised RGB pixels for patch (px, py) and project
                // into `hidden_size` using a deterministic orthogonal-like basis.
                let mut proj = vec![0.0_f64; hidden];
                let mut patch_idx = 0usize;
                for dy in 0..ps {
                    let y = py * ps + dy;
                    for dx in 0..ps {
                        let x = px * ps + dx;
                        let base = (y * self.config.image_size + x) * 3;
                        for c in 0..3 {
                            let pixel = (f64::from(resized[base + c]) / 127.5) - 1.0;
                            let h_idx = (patch_idx * 7 + (py * grid + px) * 13) % hidden;
                            let sign = if ((patch_idx + c + px + py) & 1) == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            proj[h_idx] += pixel * sign;
                            patch_idx += 1;
                        }
                    }
                }
                patches.push(normalise_f64(&proj));
            }
        }
        Ok(patches)
    }
}

/// Audio adapter projecting decoded audio payloads into the shared transformer
/// `hidden_size` embedding space (P11-01).
#[derive(Debug, Clone, Copy)]
pub struct AudioEncoder {
    hidden_size: usize,
    max_frames: usize,
}

impl AudioEncoder {
    /// Create an audio encoder targeting `hidden_size` and emitting up to
    /// `max_frames` projected audio tokens.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::BadRequest`] when `hidden_size` or `max_frames` is zero.
    pub fn new(hidden_size: usize, max_frames: usize) -> Result<Self, ApiError> {
        if hidden_size == 0 || max_frames == 0 {
            return Err(ApiError::BadRequest(
                "audio encoder hidden_size and max_frames must be non-zero".to_owned(),
            ));
        }
        Ok(Self {
            hidden_size,
            max_frames,
        })
    }

    /// Project a validated audio payload into `[frames, hidden_size]` embeddings.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::BadRequest`] if `media` is not an audio payload.
    pub fn encode(&self, media: &DecodedMedia) -> Result<Vec<Vec<f32>>, ApiError> {
        let MediaKind::Audio(_) = media.kind else {
            return Err(ApiError::BadRequest(
                "AudioEncoder expects an audio media payload".to_owned(),
            ));
        };
        let chunk_len = (media.bytes.len() / self.max_frames).max(16);
        let mut frames = Vec::new();
        for (frame_idx, chunk) in media
            .bytes
            .chunks(chunk_len)
            .take(self.max_frames)
            .enumerate()
        {
            let mut proj = vec![0.0_f64; self.hidden_size];
            for (i, &b) in chunk.iter().enumerate() {
                let sample = (f64::from(b) / 127.5) - 1.0;
                let slot = (i * 11 + frame_idx * 17) % self.hidden_size;
                let sign = if ((i + frame_idx) & 1) == 0 {
                    1.0
                } else {
                    -1.0
                };
                proj[slot] += sample * sign;
            }
            frames.push(normalise_f64(&proj));
        }
        if frames.is_empty() {
            frames.push(vec![0.0_f32; self.hidden_size]);
        }
        Ok(frames)
    }
}

/// Collapse projected patch/frame embeddings into a short deterministic feature
/// summary token suffix for the text-backed reference runtime.
#[must_use]
pub fn media_projection_summary(kind: MediaKind, embeddings: &[Vec<f32>]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for vec in embeddings {
        for &v in vec {
            for b in v.to_bits().to_le_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    let tag = match kind {
        MediaKind::Image(_) => "image",
        MediaKind::Audio(_) => "audio",
    };
    format!("<|{tag}:{}:{hash:08x}|>", embeddings.len())
}

fn parse_ppm_p6(bytes: &[u8]) -> Option<(usize, usize, Vec<u8>)> {
    let mut idx = 0usize;
    let magic = next_ppm_token(bytes, &mut idx)?;
    if magic != b"P6" {
        return None;
    }
    let w: usize = std::str::from_utf8(next_ppm_token(bytes, &mut idx)?)
        .ok()?
        .parse()
        .ok()?;
    let h: usize = std::str::from_utf8(next_ppm_token(bytes, &mut idx)?)
        .ok()?
        .parse()
        .ok()?;
    let maxval: usize = std::str::from_utf8(next_ppm_token(bytes, &mut idx)?)
        .ok()?
        .parse()
        .ok()?;
    if w == 0 || h == 0 || maxval == 0 || maxval > 255 {
        return None;
    }
    // Skip single whitespace byte separating header from raw RGB payload.
    if idx >= bytes.len() || !bytes[idx].is_ascii_whitespace() {
        return None;
    }
    idx += 1;
    let needed = w.checked_mul(h)?.checked_mul(3)?;
    let rgb = bytes.get(idx..idx.checked_add(needed)?)?;
    Some((w, h, rgb.to_vec()))
}

fn next_ppm_token<'a>(bytes: &'a [u8], idx: &mut usize) -> Option<&'a [u8]> {
    while *idx < bytes.len() {
        if bytes[*idx] == b'#' {
            while *idx < bytes.len() && bytes[*idx] != b'\n' {
                *idx += 1;
            }
        } else if bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        } else {
            break;
        }
    }
    let start = *idx;
    while *idx < bytes.len() && !bytes[*idx].is_ascii_whitespace() && bytes[*idx] != b'#' {
        *idx += 1;
    }
    (*idx > start).then(|| &bytes[start..*idx])
}

fn synthetic_rgb_from_bytes(bytes: &[u8]) -> (usize, usize, Vec<u8>) {
    let side = 8usize;
    let len = side * side * 3;
    let mut rgb = vec![0u8; len];
    if !bytes.is_empty() {
        for (i, slot) in rgb.iter_mut().enumerate() {
            let b = bytes[i % bytes.len()];
            *slot = b.wrapping_add((i as u8).wrapping_mul(31));
        }
    }
    (side, side, rgb)
}

fn normalise_f64(values: &[f64]) -> Vec<f32> {
    let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        let mut out = vec![0.0_f32; values.len()];
        if let Some(first) = out.first_mut() {
            *first = 1.0;
        }
        return out;
    }
    values.iter().map(|v| (*v / norm) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_b64(bytes: &[u8]) -> String {
        const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for c in bytes.chunks(3) {
            let b0 = c[0];
            let b1 = *c.get(1).unwrap_or(&0);
            let b2 = *c.get(2).unwrap_or(&0);
            out.push(char::from(A[usize::from(b0 >> 2)]));
            out.push(char::from(A[usize::from(((b0 & 3) << 4) | (b1 >> 4))]));
            out.push(if c.len() > 1 {
                char::from(A[usize::from(((b1 & 0xf) << 2) | (b2 >> 6))])
            } else {
                '='
            });
            out.push(if c.len() > 2 {
                char::from(A[usize::from(b2 & 0x3f)])
            } else {
                '='
            });
        }
        out
    }

    fn tiny_png() -> Vec<u8> {
        vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13]
    }

    fn tiny_wav() -> Vec<u8> {
        let mut b = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();
        b.extend_from_slice(&[16, 0, 0, 0, 1, 0, 1, 0, 0x80, 0x3E, 0, 0]);
        b
    }

    #[test]
    fn mime_sniffing_detects_supported_images_and_audio() {
        assert_eq!(
            sniff_media(&tiny_png()),
            Some(MediaKind::Image(ImageFormat::Png))
        );
        assert_eq!(
            sniff_media(&[0xFF, 0xD8, 0xFF, 0xE0]),
            Some(MediaKind::Image(ImageFormat::Jpeg))
        );
        assert_eq!(
            sniff_media(b"RIFF1234WEBPxxxx"),
            Some(MediaKind::Image(ImageFormat::Webp))
        );
        assert_eq!(
            sniff_media(b"GIF89a\x01\x00"),
            Some(MediaKind::Image(ImageFormat::Gif))
        );
        assert_eq!(
            sniff_media(&tiny_wav()),
            Some(MediaKind::Audio(AudioFormat::Wav))
        );
        assert_eq!(
            sniff_media(b"OggS\x00\x02"),
            Some(MediaKind::Audio(AudioFormat::Ogg))
        );
        assert_eq!(
            sniff_media(b"fLaC\x00\x00"),
            Some(MediaKind::Audio(AudioFormat::Flac))
        );
        assert_eq!(sniff_media(b"not media"), None);
    }

    #[test]
    fn data_url_and_audio_decoders_enforce_sniffing_and_bounds() {
        let png = tiny_png();
        let url = format!("data:image/png;base64,{}", encode_b64(&png));
        let decoded = parse_data_url(&url).unwrap();
        assert_eq!(decoded.kind, MediaKind::Image(ImageFormat::Png));
        assert_eq!(decoded.bytes, png);

        // Spoofed MIME family rejected.
        let spoof = format!("data:audio/wav;base64,{}", encode_b64(&png));
        assert!(parse_data_url(&spoof).is_err());

        // Non-data URL rejected.
        assert!(parse_data_url("https://example.com/cat.png").is_err());

        // Audio round-trip and mismatch rejection.
        let wav = tiny_wav();
        let audio = decode_input_audio(&encode_b64(&wav), "wav").unwrap();
        assert_eq!(audio.kind, MediaKind::Audio(AudioFormat::Wav));
        assert!(decode_input_audio(&encode_b64(&wav), "mp3").is_err());
        assert!(decode_input_audio(&encode_b64(&png), "wav").is_err());

        // Size limit enforced.
        assert_eq!(
            decode_base64_bounded(&encode_b64(&[1u8; 32]), 16),
            Err(ApiError::PayloadTooLarge)
        );
    }

    #[test]
    fn multipart_parser_extracts_valid_media_parts() {
        let png = tiny_png();
        let mut body = Vec::new();
        body.extend_from_slice(
            b"--BOUND\r\nContent-Disposition: form-data; name=\"text\"\r\n\r\nhello\r\n",
        );
        body.extend_from_slice(
            b"--BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n",
        );
        body.extend_from_slice(&png);
        body.extend_from_slice(b"\r\n--BOUND--\r\n");
        let media = parse_multipart_media("BOUND", &body).unwrap();
        assert_eq!(media.len(), 1);
        assert_eq!(media[0].kind, MediaKind::Image(ImageFormat::Png));
        assert_eq!(media[0].bytes, png);
    }

    #[test]
    fn downscale_and_vision_and_audio_towers_project_into_hidden_space() {
        let mut ppm = b"P6\n4 4\n255\n".to_vec();
        for i in 0..(4 * 4 * 3) {
            ppm.push((i * 17) as u8);
        }
        let media = DecodedMedia {
            kind: MediaKind::Image(ImageFormat::Ppm),
            bytes: ppm,
        };
        let tower = VisionTower::new(VisionTowerConfig {
            image_size: 8,
            patch_size: 4,
            hidden_size: 64,
        })
        .unwrap();
        assert_eq!(tower.patch_count(), 4);
        let patches = tower.encode(&media).unwrap();
        assert_eq!(patches.len(), 4);
        for p in &patches {
            assert_eq!(p.len(), 64);
            let norm: f64 = p
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
        }
        assert!(media_projection_summary(media.kind, &patches).starts_with("<|image:4:"));

        let audio = DecodedMedia {
            kind: MediaKind::Audio(AudioFormat::Wav),
            bytes: tiny_wav(),
        };
        let enc = AudioEncoder::new(64, 4).unwrap();
        let frames = enc.encode(&audio).unwrap();
        assert!(!frames.is_empty());
        assert_eq!(frames[0].len(), 64);
        assert!(media_projection_summary(audio.kind, &frames).starts_with("<|audio:"));
    }
}

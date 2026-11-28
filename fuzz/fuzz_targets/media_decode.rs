#![no_main]

use libfuzzer_sys::fuzz_target;
use quarrel_api::multimodal::{
    AudioEncoder, DecodedMedia, MediaKind, VisionTower, VisionTowerConfig, decode_base64_bounded,
    decode_input_audio, downscale_rgb, parse_data_url, parse_multipart_media, sniff_media,
};

// Multimodal decoders handle untrusted base64 data URLs, multipart form uploads,
// raw audio blobs and PPM/RGB frames on the HTTP plane. Arbitrary bytes must
// stay inside typed ApiError returns and never panic or allocate unbounded memory.
fuzz_target!(|data: &[u8]| {
    let kind = sniff_media(data);

    if let Ok(text) = std::str::from_utf8(data) {
        let _ = decode_base64_bounded(text, 64 * 1024);
        let _ = parse_data_url(text);
        let _ = decode_input_audio(text, "wav");
        let _ = decode_input_audio(text, "");
    }

    if data.len() >= 2 {
        let boundary_len = usize::from(data[0] % 24) + 1;
        if let Some(raw_boundary) = data.get(1..1 + boundary_len) {
            if let Ok(boundary) = std::str::from_utf8(raw_boundary) {
                let body = &data[1 + boundary_len..];
                let _ = parse_multipart_media(boundary, body);
            }
        }
    }

    if data.len() >= 4 {
        let src_w = usize::from(data[0] % 16);
        let src_h = usize::from(data[1] % 16);
        let dst_w = usize::from(data[2] % 16);
        let dst_h = usize::from(data[3] % 16);
        let _ = downscale_rgb(&data[4..], src_w, src_h, dst_w, dst_h);
    }

    if let Some(kind) = kind {
        let bounded = &data[..data.len().min(64 * 1024)];
        let media = DecodedMedia {
            kind,
            bytes: bounded.to_vec(),
        };
        if let Ok(tower) = VisionTower::new(VisionTowerConfig {
            image_size: 14,
            patch_size: 7,
            hidden_size: 32,
        }) {
            if matches!(kind, MediaKind::Image(_)) {
                let _ = tower.encode(&media);
            }
        }
        if let Ok(audio) = AudioEncoder::new(32, 8) {
            if matches!(kind, MediaKind::Audio(_)) {
                let _ = audio.encode(&media);
            }
        }
    }
});

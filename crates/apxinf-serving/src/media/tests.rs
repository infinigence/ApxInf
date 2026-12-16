use super::*;
use image::{Rgb, RgbImage};
fn message(content: Value) -> ChatCompletionMessage {
    serde_json::from_value(json!({"role":"user","content":content})).unwrap()
}
fn encoded(format: ImageFormat, width: u32, height: u32) -> Vec<u8> {
    let image = RgbImage::from_fn(width, height, |x, y| {
        Rgb([(x % 256) as u8, (y % 256) as u8, 50])
    });
    let mut bytes = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut bytes, format)
        .unwrap();
    bytes.into_inner()
}
fn part(bytes: &[u8], mime: &str) -> Value {
    json!({"type":"image_url","image_url":{"url":format!("data:{mime};base64,{}",base64::encode(bytes))}})
}
#[test]
fn decoded_images_preserve_message_and_block_order_in_memory() {
    let image = part(&encoded(ImageFormat::Png, 12, 8), "image/png");
    let (messages, images) = decode_messages(
        vec![
            message(json!([{"type":"text","text":"before"},image,{"type":"text","text":"after"}])),
            message(json!([{"type":"text","text":"next"}])),
        ],
        MediaLimits::default(),
    )
    .unwrap();
    assert_eq!(images.len(), 1);
    assert_eq!((images[0].width, images[0].height), (12, 8));
    assert_eq!(
        messages[0].content.as_ref().unwrap()[1],
        json!({"type":"image"})
    );
    assert_eq!(messages[1].content, Some(json!("next")));
    assert!(!serde_json::to_string(&messages).unwrap().contains("base64"));
}
#[test]
fn exif_orientation_is_applied_before_rgb_admission() {
    let jpeg = encoded(ImageFormat::Jpeg, 12, 8);
    let original = image::load_from_memory(&jpeg).unwrap();
    for orientation in [2u8, 6, 8] {
        let mut exif = b"Exif\0\0II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
        exif.extend([orientation, 0, 0, 0, 0, 0, 0, 0]);
        let mut bytes = jpeg[..2].to_vec();
        bytes.extend([0xff, 0xe1]);
        bytes.extend(((exif.len() + 2) as u16).to_be_bytes());
        bytes.extend(exif);
        bytes.extend(&jpeg[2..]);
        let (_, images) = decode_messages(
            vec![message(json!([part(&bytes, "image/jpeg")]))],
            MediaLimits::default(),
        )
        .unwrap();
        let expected = match orientation {
            2 => original.fliph(),
            6 => original.rotate90(),
            _ => original.rotate270(),
        }
        .into_rgb8();
        assert_eq!(images[0].rgb, expected.as_raw().as_slice());
        assert_eq!(
            (images[0].width, images[0].height),
            (expected.width() as usize, expected.height() as usize)
        );
    }
}
#[test]
fn bad_containers_urls_roles_and_configured_limits_fail_before_admission() {
    let good = part(&encoded(ImageFormat::Png, 12, 8), "image/png");
    for url in [
        "https://example.com/x.png",
        "file:///x.png",
        "data:image/png;base64,!",
        "data:image/png;base64,iVBORw0KGgo=",
    ] {
        assert!(decode_messages(
            vec![message(
                json!([{"type":"image_url","image_url":{"url":url}}])
            )],
            MediaLimits::default()
        )
        .is_err());
    }
    for limits in [
        MediaLimits {
            image_bytes: 8,
            ..MediaLimits::default()
        },
        MediaLimits {
            image_dimension: 8,
            ..MediaLimits::default()
        },
        MediaLimits {
            decoded_pixels: 32,
            ..MediaLimits::default()
        },
    ] {
        assert_eq!(
            decode_messages(vec![message(json!([good.clone()]))], limits)
                .unwrap_err()
                .status,
            axum::http::StatusCode::BAD_REQUEST
        );
    }
    let mut tool = message(json!([good]));
    tool.role = "tool".into();
    assert!(decode_messages(vec![tool], MediaLimits::default()).is_err());
}

#[test]
fn decoded_cache_preserves_order_limits_and_request_ownership() {
    let cache = Mutex::new(DecodedImageCache::new(2, 10000));
    let a = part(&encoded(ImageFormat::Png, 12, 8), "image/png");
    let b = part(&encoded(ImageFormat::Png, 8, 12), "image/png");
    let run = |parts, limits| decode_messages_cached(vec![message(parts)], limits, Some(&cache));
    let (_, mut first) = run(json!([a.clone(), b.clone()]), MediaLimits::default()).unwrap();
    let expected = first[0].rgb.clone();
    first[0].rgb.fill(0);
    let (_, second) = run(json!([b.clone(), a.clone()]), MediaLimits::default()).unwrap();
    assert_eq!((second[0].width, second[0].height), (8, 12));
    assert_eq!(second[1].rgb, expected);
    assert_eq!(cache.lock().unwrap().hits, 2);
    assert!(run(
        json!([a.clone()]),
        MediaLimits {
            image_dimension: 8,
            ..MediaLimits::default()
        }
    )
    .is_err());
    assert!(run(
        json!([a.clone(), a.clone()]),
        MediaLimits {
            decoded_pixels: 100,
            ..MediaLimits::default()
        }
    )
    .is_err());
    assert!(run(
        json!([a]),
        MediaLimits {
            image_bytes: 8,
            ..MediaLimits::default()
        }
    )
    .is_err());
    assert_eq!(cache.lock().unwrap().entries.len(), 2);
}

#[test]
fn decoded_cache_has_byte_and_entry_bounds_and_no_negative_entries() {
    let cache = Mutex::new(DecodedImageCache::new(2, 3 * 12 * 8));
    let a = part(&encoded(ImageFormat::Png, 12, 8), "image/png");
    let b = part(&encoded(ImageFormat::Png, 8, 12), "image/png");
    for p in [a.clone(), b, a] {
        decode_messages_cached(
            vec![message(json!([p]))],
            MediaLimits::default(),
            Some(&cache),
        )
        .unwrap();
        let c = cache.lock().unwrap();
        assert_eq!(c.entries.len(), 1);
        assert_eq!(c.bytes, 3 * 12 * 8);
    }
    assert_eq!(cache.lock().unwrap().hits, 0);
    let bad = part(b"broken", "image/png");
    assert!(decode_messages_cached(
        vec![message(json!([bad]))],
        MediaLimits::default(),
        Some(&cache)
    )
    .is_err());
    assert_eq!(cache.lock().unwrap().entries.len(), 1);
}

#[test]
#[ignore = "isolated CPU benchmark; two warmups and ten scored requests"]
fn decoded_rgb_cache_benchmark() {
    use std::time::Instant;
    for side in [256, 1024, 2048] {
        let bytes = encoded(ImageFormat::Png, side, side);
        let input = vec![message(json!([
            part(&bytes, "image/png"),
            part(&bytes, "image/png")
        ]))];
        let cache = Mutex::new(DecodedImageCache::default());
        let mut report = Vec::new();
        for arm in ["uncached", "cached"] {
            let mut times = Vec::new();
            for i in 0..12 {
                let request = input.clone();
                let start = Instant::now();
                let result = decode_messages_cached(
                    request,
                    MediaLimits::default(),
                    (arm == "cached").then_some(&cache),
                )
                .unwrap();
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(result.1.len(), 2);
                if i >= 2 {
                    times.push(ms);
                }
            }
            times.sort_by(f64::total_cmp);
            report.push((arm, (times[4] + times[5]) / 2.));
        }
        println!(
            "media_cache_benchmark {}",
            json!({"side":side,"images":2,"warmups":2,"measurements":10,"median_ms":report})
        );
    }
}

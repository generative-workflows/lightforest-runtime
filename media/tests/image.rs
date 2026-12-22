#![cfg(feature = "ffmpeg")]
use std::io::{Cursor, Write};

use lightforest_media::{Image, image};

#[test]
fn decode_packed_image_from_memory() {
    let source = b"P6\n2 1\n255\n\0\x01\x02\x03\x04\x05";
    let picture = image::decode(Cursor::new(source)).unwrap();
    let Image::Rgb8(rgb) = &picture else {
        panic!("expected RGB8")
    };
    assert_eq!(rgb.pixels(), &[[0, 1, 2], [3, 4, 5]]);
    assert_eq!(picture.into_rgba8().unwrap().pixels()[1], [3, 4, 5, 255]);
}

#[test]
fn nested_files_cannot_be_opened() {
    let mut file = tempfile::Builder::new()
        .prefix("nested")
        .suffix(".ppm")
        .tempfile_in(".")
        .unwrap();
    file.write_all(b"P6\n1 1\n255\n123").unwrap();
    let name = file.path().file_name().unwrap().to_str().unwrap();
    let playlist = format!("ffconcat version 1.0\nfile '{name}'\n");
    assert!(image::decode(Cursor::new(playlist)).is_err());
}

#[test]
fn storage_conversions_preserve_the_transfer_function() {
    use lightforest_media::{ColorInfo, ImageBuffer};
    let source = Image::Rgb8(
        ImageBuffer::new(
            3,
            1,
            vec![[0, 0, 0], [128, 128, 128], [255, 255, 255]],
            ColorInfo::SRGB,
        )
        .unwrap(),
    );
    let float = source.clone().into_rgb_f32().unwrap();
    assert_eq!(float.color(), ColorInfo::SRGB);
    assert!((float.pixels()[1][1] - 128.0 / 255.0).abs() < 0.005);
    let rgba = source.clone().into_rgba16().unwrap();
    assert_eq!(rgba.pixels()[1][3], u16::MAX);
    assert_eq!(source.clone().into_gray8().unwrap().pixels().len(), 3);
    assert_eq!(source.clone().into_gray16().unwrap().pixels().len(), 3);
    assert_eq!(source.clone().into_rgb16().unwrap().pixels().len(), 3);
    assert_eq!(source.into_rgba_f32().unwrap().pixels().len(), 3);
}

use std::io::Write;

use lightforest_media::{ColorInfo, Image, ImageFormat, PixelFormat, Rect};

#[test]
fn plane_count_matches_the_storage_layout() {
    for (pixels, count) in [
        (PixelFormat::RGB8, 1),
        (PixelFormat::NV12, 2),
        (PixelFormat::YUV420P, 3),
        (PixelFormat::YUVA420P, 4),
    ] {
        let format = ImageFormat {
            pixels,
            color: ColorInfo::UNKNOWN,
        };
        let image = Image::new(16, 12, format).unwrap();
        assert_eq!(pixels.plane_count(), count);
        assert_eq!(image.plane_count(), count);
        assert_eq!(image.planes().count(), count);
        assert!(image.plane(count).is_none());
        assert_eq!(image.into_mut().unwrap().plane_count(), count);
    }
}

#[test]
fn retained_pixels_survive_the_original() {
    let image = Image::new(17, 9, ImageFormat::SRGB8).unwrap();
    let retained = image.try_clone().unwrap();
    let address = image.plane(0).unwrap().row(0).unwrap().as_ptr();
    drop(image);
    let plane = retained.plane(0).unwrap();
    assert_eq!(plane.row(0).unwrap().as_ptr(), address);
    assert_eq!(plane.row(8).unwrap(), &[0; 51]);
    assert!(plane.row(9).is_none());
    assert_eq!(plane.rows().count(), 9);
}

#[test]
fn decode_and_edit_a_retained_image() {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"P6\n2 1\n255\n\0\x01\x02\x03\x04\x05")
        .unwrap();
    let image = Image::open(file).unwrap();
    assert_eq!(image.format().pixels, PixelFormat::RGB8);
    let mut other = image.try_clone().unwrap().into_mut().unwrap();
    other.row_mut(0, 0).unwrap()[3] = 10;
    let crop = other
        .freeze()
        .crop(Rect {
            x: 1,
            y: 0,
            width: 1,
            height: 1,
        })
        .unwrap();
    assert_eq!(crop.plane(0).unwrap().row(0).unwrap(), &[10, 4, 5]);
    assert_eq!(image.plane(0).unwrap().row(0).unwrap()[3], 3);
    let large = crop
        .resize(12, 8)
        .unwrap()
        .convert(ImageFormat::SRGBA8)
        .unwrap();
    assert_eq!(large.plane(0).unwrap().row(7).unwrap().len(), 48);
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
    let mut input = tempfile::tempfile().unwrap();
    input.write_all(playlist.as_bytes()).unwrap();
    assert!(Image::open(input).is_err());
}

#[test]
fn resizing_to_fit_preserves_aspect_ratio() {
    let image = Image::new(32, 16, ImageFormat::SRGB8).unwrap();
    for (bounds, expected) in [((12, 12), (12, 6)), ((20, 4), (8, 4)), ((1, 1), (1, 1))] {
        let fit = image.resize_to_fit(bounds.0, bounds.1).unwrap();
        assert_eq!((fit.width(), fit.height()), expected);
    }
    assert!(image.resize_to_fit(0, 8).is_err());
}

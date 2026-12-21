use lightforest_media::{
    ColorInfo, ColorPrimaries, ColorRange, ColorSpace, ColorTransfer, Image, ImageFormat,
    PixelFormat, RationalTime, VideoCodec, VideoFile, VideoFrame, VideoWriter, sample_frames,
};
use std::fs::File;

fn ms(n: i64) -> RationalTime {
    RationalTime::from_millis(n)
}

const HDR: ImageFormat = ImageFormat {
    pixels: PixelFormat::YUV420P10,
    color: ColorInfo {
        primaries: ColorPrimaries::BT2020,
        transfer: ColorTransfer::PQ,
        matrix: ColorSpace::BT2020_NCL,
        range: ColorRange::LIMITED,
    },
};

fn recording() -> File {
    let mut output = tempfile::tempfile().unwrap();
    let mut writer = VideoWriter::new(&mut output, VideoCodec::Ffv1).unwrap();
    for (i, (time, duration)) in [(0, 40), (40, 120), (160, 40), (200, 160), (360, 40)]
        .into_iter()
        .enumerate()
    {
        let mut image = Image::new(96, 64, HDR).unwrap().into_mut().unwrap();
        image.row_mut(0, 0).unwrap()[..2].copy_from_slice(&(512 + i as u16).to_le_bytes());
        writer
            .write(&VideoFrame {
                image: image.freeze(),
                timestamp: ms(time),
                duration: Some(ms(duration)),
            })
            .unwrap();
    }
    writer.finish().unwrap();
    output
}

#[test]
fn native_ten_bit_round_trip() {
    let file = VideoFile::open(recording()).unwrap();
    assert_eq!(file.metadata().format, Some(HDR));
    assert!(file.metadata().audio.is_none());
    assert!(file.audio().unwrap().is_none());
    assert!(file.read_range(ms(0)..ms(100)).unwrap().audio().is_none());
    let frames = file
        .video()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(frames.len(), 5);
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(frame.image.format(), HDR);
        assert_eq!(
            &frame.image.plane(0).unwrap().row(0).unwrap()[..2],
            &(512 + i as u16).to_le_bytes()
        );
    }
    let smaller = frames[0].image.resize(48, 32).unwrap();
    assert_eq!(smaller.format(), HDR);
    assert_eq!(smaller.plane(0).unwrap().row_bytes(), 96);
    assert_eq!(smaller.plane(1).unwrap().height(), 16);
}

#[test]
fn independent_cursors_and_half_open_ranges() {
    let file = VideoFile::open(recording()).unwrap();
    let mut a = file.video().unwrap();
    let mut b = file.video().unwrap();
    a.seek(ms(150)).unwrap();
    assert_eq!(a.next().unwrap().unwrap().timestamp, ms(40));
    assert_eq!(b.next().unwrap().unwrap().timestamp, ms(0));
    assert_eq!(a.next().unwrap().unwrap().timestamp, ms(160));
    let frames = sample_frames(file.video().unwrap(), &[ms(250), ms(50), ms(50)]).unwrap();
    assert_eq!(frames[0].timestamp, ms(200));
    assert_eq!(frames[1].timestamp, ms(40));
    assert_eq!(
        frames[1].image.plane(0).unwrap().row(0).unwrap().as_ptr(),
        frames[2].image.plane(0).unwrap().row(0).unwrap().as_ptr()
    );
    let clip = a.read_range(ms(120)..ms(200)).unwrap();
    assert_eq!(clip.frames().len(), 2);
    assert_eq!(clip.frames()[1].timestamp, ms(40));
    let section = clip.slice(ms(15)..ms(55)).unwrap();
    assert_eq!(section.duration(), ms(40));
    assert_eq!(section.frame_at(ms(24)).unwrap().timestamp, ms(0));
    assert_eq!(section.frame_at(ms(25)).unwrap().timestamp, ms(25));
    assert!(section.frame_at(ms(40)).is_none());
    assert_eq!(a.next().unwrap().unwrap().timestamp, ms(200));
}

#[test]
fn image_open_takes_the_first_frame() {
    let image = Image::open(recording()).unwrap();
    assert_eq!(image.format(), HDR);
    assert_eq!(
        &image.plane(0).unwrap().row(0).unwrap()[..2],
        &512u16.to_le_bytes()
    );
}

#[test]
fn readers_yield_native_images_after_seeking() {
    let file = VideoFile::open(recording()).unwrap();
    let mut reader = file.video().unwrap();
    reader.seek(ms(150)).unwrap();
    for timestamp in [ms(40), ms(160)] {
        let frame = reader.next().unwrap().unwrap();
        assert_eq!(frame.timestamp, timestamp);
        assert_eq!(frame.image.format(), HDR);
        let resized = frame.image.resize_to_fit(48, 48).unwrap();
        assert_eq!((resized.width(), resized.height()), (48, 32));
        assert_eq!((frame.image.width(), frame.image.height()), (96, 64));
    }
}

#[test]
fn sampling_a_file_stops_at_its_end() {
    let file = VideoFile::open(recording()).unwrap();
    let end = file.metadata().duration.unwrap();
    let last = sample_frames(file.video().unwrap(), &[ms(399)]).unwrap();
    assert_eq!(last[0].timestamp, ms(360));
    assert!(sample_frames(file.video().unwrap(), &[end]).is_err());
}

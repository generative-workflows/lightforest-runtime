use lightforest_media::{ColorInfo, ErrorKind, ImageBuffer};

#[test]
fn operations_only_need_rows_and_contiguous_pixels() {
    let mut image = ImageBuffer::new(3, 2, vec![0u16, 1, 2, 3, 4, 5], ColorInfo::UNKNOWN).unwrap();
    for row in image.rows_mut() {
        row.reverse();
    }
    let crop: Vec<_> = image.rows().flat_map(|row| &row[1..]).copied().collect();
    assert_eq!(crop, [1, 0, 4, 3]);
    let doubled: Vec<_> = image.pixels().iter().flat_map(|&p| [p, p]).collect();
    assert_eq!(doubled, [2, 2, 1, 1, 0, 0, 5, 5, 4, 4, 3, 3]);
    assert_eq!(
        ImageBuffer::new(1, 2, vec![0u8], ColorInfo::UNKNOWN)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn audio_frames_are_groups_of_channels() {
    use lightforest_media::Audio;
    let mut audio = Audio::new(vec![1., 2., 3., 4.], 8000, 2).unwrap();
    assert_eq!(audio.len(), 2);
    assert_eq!(audio.duration(), 0.00025);
    for frame in audio.frames_mut() {
        frame.swap(0, 1);
    }
    assert_eq!(audio.frames().next_back().unwrap(), &[4., 3.]);
    assert_eq!(audio.into_samples(), [2., 1., 4., 3.]);
    assert!(Audio::new(vec![0.], 44100, 2).is_err());
    assert!(Audio::new(vec![], 0, 2).is_err());
    assert!(Audio::new(vec![], 44100, 0).is_err());
    assert!(Audio::new(vec![], 44100, 2).unwrap().is_empty());
}

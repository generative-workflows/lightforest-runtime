use futures_lite::future::{block_on, poll_once};
use lightforest_capture::{
    AudioFormat, AudioRange, AudioRequest, AudioStream, BufferedAudioStream,
};
use std::time::{Duration, Instant};

#[test]
fn requested_sample_rate_must_be_available_with_requested_channel_count() {
    let default = AudioFormat {
        sample_rate: 48000,
        channels: 2,
    };
    let modes = [
        AudioRange {
            channels: 2,
            min_sample_rate: 44100,
            max_sample_rate: 48000,
        },
        AudioRange {
            channels: 1,
            min_sample_rate: 16000,
            max_sample_rate: 16000,
        },
    ];
    assert_eq!(
        AudioRequest::default().select(&modes, default).unwrap(),
        default
    );
    let mut request = AudioRequest {
        channels: Some(1),
        ..Default::default()
    };
    assert_eq!(request.select(&modes, default).unwrap().sample_rate, 16000);
    request.sample_rate = Some(44100);
    assert!(request.select(&modes, default).is_err());
}

#[test]
fn stereo_retention_and_positions_count_samples_per_channel() {
    block_on(async {
        let start = Instant::now();
        let (mut input, stream) = AudioStream::channel(AudioFormat {
            sample_rate: 1000,
            channels: 2,
        })
        .unwrap();
        let mut stream: BufferedAudioStream = stream.buffered(3).unwrap();
        input.push([0., 1., 2., 3.].into_iter(), start).unwrap();
        assert!(stream.try_read(3).unwrap().is_none());
        assert!(poll_once(stream.read(3)).await.is_none());
        input
            .push(
                [4., 5., 6., 7.].into_iter(),
                start + Duration::from_millis(2),
            )
            .unwrap();
        let capture = stream.read(3).await.unwrap();
        assert_eq!(capture.audio.samples(), &[2., 3., 4., 5., 6., 7.]);
        assert_eq!(capture.first_sample, 1);
        assert_eq!(capture.timestamp, start + Duration::from_millis(1));
        assert!(stream.try_read(0).is_err());
        assert!(stream.try_read(4).is_err());
        drop(input);
        assert!(stream.read(1).await.is_err());
    })
}

#[test]
fn buffering_starts_empty_and_preserves_the_sample_clock() {
    let start = Instant::now();
    let format = AudioFormat {
        sample_rate: 1000,
        channels: 2,
    };
    let (mut input, stream) = AudioStream::channel(format).unwrap();
    input.push([0., 1., 2., 3.].into_iter(), start).unwrap();
    let mut samples = stream.buffered(2).unwrap();
    assert_eq!(samples.format(), format);
    assert!(samples.try_read(1).unwrap().is_none());
    let next = start + Duration::from_millis(2);
    input.push([4., 5.].into_iter(), next).unwrap();
    let captured = samples.try_read(1).unwrap().unwrap();
    assert_eq!(captured.audio.samples(), &[4., 5.]);
    assert_eq!(captured.first_sample, 2);
    assert_eq!(captured.timestamp, next);
}

#[test]
fn malformed_ranges_do_not_panic_or_negotiate() {
    let default = AudioFormat {
        sample_rate: 48000,
        channels: 2,
    };
    let malformed = AudioRange {
        channels: 2,
        min_sample_rate: 48000,
        max_sample_rate: 8000,
    };
    assert!(
        AudioRequest::default()
            .select(&[malformed], default)
            .is_err()
    );
}

#[test]
fn closing_a_microphone_interrupts_a_pending_read() {
    block_on(async {
        let (mut input, mut stream) = AudioStream::channel(AudioFormat {
            sample_rate: 48000,
            channels: 2,
        })
        .unwrap();
        let close = stream.close_handle();
        let mut waiting = Box::pin(stream.read(480));
        assert!(poll_once(&mut waiting).await.is_none());
        close.close();
        assert!(waiting.await.is_err());
        assert!(input.push([0., 0.].into_iter(), Instant::now()).is_err());
    });
}

use futures_lite::future::block_on;
use lightforest_capture::{cameras, microphones};

#[test]
#[ignore = "opens a physical camera"]
fn capture_a_picture() {
    block_on(async {
        let camera = cameras().await.unwrap().remove(0);
        let mut stream = camera.open(Default::default()).await.unwrap();
        let frame = stream.read().await.unwrap();
        assert_eq!(frame.image.width(), stream.format().width);
        assert_eq!(frame.image.height(), stream.format().height);
        stream.close();
    });
}

#[test]
#[ignore = "opens a physical microphone"]
fn capture_samples() {
    block_on(async {
        let mic = microphones().await.unwrap().remove(0);
        let mut stream = mic.open(Default::default()).await.unwrap();
        let capture = stream.read(256).await.unwrap();
        assert_eq!(capture.audio.len(), 256);
        assert_eq!(capture.audio.channels(), stream.format().channels);
        stream.close();
    });
}

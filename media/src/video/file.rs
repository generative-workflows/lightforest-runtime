use std::fs::File;
use std::ops::Range;

use super::buffer::{self, VideoBuffer};
use super::reader::{self, VideoReader};
use crate::ffmpeg::{Input, Track};
use crate::{AudioMetadata, AudioReader, Error, ImageFormat, RationalTime, audio, error};

#[derive(Clone, Copy, Debug)]
pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    /// Declared stream format. Each decoded image carries its actual format.
    pub format: Option<ImageFormat>,
    pub duration: Option<RationalTime>,
    /// The default soundtrack, timed relative to the first video frame.
    pub audio: Option<AudioMetadata>,
}

pub struct VideoFile {
    file: File,
    metadata: VideoMetadata,
}

impl VideoFile {
    pub fn open(file: File) -> Result<Self, Error> {
        let metadata = {
            let input = Input::open(&file, Track::Video)?;
            let params = input.parameters();
            if params.width <= 0 || params.height <= 0 {
                return Err(error::invalid_data("missing video dimensions"));
            }
            VideoMetadata {
                width: params.width as u32,
                height: params.height as u32,
                format: input.image_format(),
                duration: input.duration()?,
                audio: audio::soundtrack(input)?,
            }
        };
        Ok(Self { file, metadata })
    }

    pub fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }
    pub fn into_inner(self) -> File {
        self.file
    }

    /// Decode only the picture track, with the first frame at time zero.
    pub fn video(&self) -> Result<VideoReader<'_>, Error> {
        reader::open(&self.file, self.metadata.duration)
    }

    /// Open an independent audio cursor on the same timeline as the video.
    pub fn audio(&self) -> Result<Option<AudioReader<'_>>, Error> {
        self.metadata
            .audio
            .map(|metadata| audio::open(&self.file, metadata))
            .transpose()
    }

    /// Read both tracks within a half-open range and rebase them to the clip.
    pub fn read_range(&self, range: Range<RationalTime>) -> Result<VideoBuffer, Error> {
        let clip = self.video()?.read_range(range.clone())?;
        let Some(mut reader) = self.audio()? else {
            return Ok(clip);
        };
        let soundtrack = audio::read_clip(&mut reader, range)?;
        Ok(buffer::with_audio(clip, soundtrack))
    }
}

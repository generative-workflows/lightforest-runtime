use std::fs::File;

use crate::ffmpeg::{Decoder, Frame, Layout, Track};
use crate::{Error, ImageFormat, Plane, error};

#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// An immutable, independently retained CPU image.
pub struct Image {
    frame: Frame,
    format: ImageFormat,
    layout: Layout,
}

impl Image {
    /// Decode a still image, or the first frame of an animation or video.
    /// FFmpeg exposes still images as single-frame video streams.
    pub fn open(file: File) -> Result<Self, Error> {
        let decoded = Decoder::open(&file, Track::Video)?
            .next()?
            .ok_or(error::invalid_data("empty image"))?;
        from_frame(decoded.frame)
    }

    pub fn crop(&self, rect: Rect) -> Result<Self, Error> {
        from_frame(self.frame.crop(rect)?)
    }

    pub fn resize(&self, width: u32, height: u32) -> Result<Self, Error> {
        transform(self, width, height, self.format)
    }

    /// Scale to fit inside the bounds while preserving the aspect ratio.
    pub fn resize_to_fit(&self, width: u32, height: u32) -> Result<Self, Error> {
        if width == 0 || height == 0 {
            return Err(error::invalid_input("empty resize bounds"));
        }
        let (w, h) = (u64::from(self.width()), u64::from(self.height()));
        let (x, y) = (u64::from(width), u64::from(height));
        if x * h < y * w {
            self.resize(width, (h * x / w).max(1) as u32)
        } else {
            self.resize((w * y / h).max(1) as u32, height)
        }
    }

    pub fn convert(&self, format: ImageFormat) -> Result<Self, Error> {
        transform(self, self.width(), self.height(), format)
    }

    pub fn new(width: u32, height: u32, format: ImageFormat) -> Result<Self, Error> {
        from_frame(Frame::image(width, height, format)?)
    }

    pub fn try_clone(&self) -> Result<Self, Error> {
        Ok(Self {
            frame: self.frame.try_clone()?,
            format: self.format,
            layout: self.layout,
        })
    }

    pub fn width(&self) -> u32 {
        self.frame.raw().width as u32
    }
    pub fn height(&self) -> u32 {
        self.frame.raw().height as u32
    }
    pub fn format(&self) -> ImageFormat {
        self.format
    }

    pub fn plane_count(&self) -> usize {
        self.layout.len()
    }

    pub fn plane(&self, index: usize) -> Option<Plane<'_>> {
        self.frame.plane(index, &self.layout)
    }

    pub fn planes(&self) -> impl ExactSizeIterator<Item = Plane<'_>> {
        (0..self.plane_count()).map(|i| self.plane(i).expect("layout contains this plane"))
    }

    /// Detach shared buffers before allowing edits.
    pub fn into_mut(mut self) -> Result<ImageMut, Error> {
        self.frame.make_writable()?;
        Ok(ImageMut(self))
    }
}

pub fn from_frame(frame: Frame) -> Result<Image, Error> {
    Ok(Image {
        format: frame.image_format()?,
        layout: frame.layout()?,
        frame,
    })
}

fn transform(image: &Image, width: u32, height: u32, format: ImageFormat) -> Result<Image, Error> {
    if (width, height, format) == (image.width(), image.height(), image.format) {
        return image.try_clone();
    }
    from_frame(image.frame.scale(width, height, format)?)
}

pub fn frame(image: &Image) -> &Frame {
    &image.frame
}

pub struct ImageMut(Image);

impl ImageMut {
    pub fn plane_count(&self) -> usize {
        self.0.plane_count()
    }

    pub fn row_mut(&mut self, plane: usize, row: usize) -> Option<&mut [u8]> {
        self.0.frame.row_mut(plane, row)
    }
    pub fn freeze(self) -> Image {
        self.0
    }
}

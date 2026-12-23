use anyhow::{Context, Result, ensure};
use bytemuck::cast_slice;
use lightforest_media::{Audio, Image};

use super::{AtenTensor, DType, Device, Init, Tensor};

fn pixels(image: &Image) -> (i64, DType, &[u8]) {
    match image {
        Image::Gray8(img) => (1, DType::U8, img.pixels()),
        Image::Gray16(img) => (1, DType::I32, cast_slice(img.pixels())),
        Image::Rgb8(img) => (3, DType::U8, cast_slice(img.pixels())),
        Image::Rgba8(img) => (4, DType::U8, cast_slice(img.pixels())),
        Image::Rgb16(img) => (3, DType::I32, cast_slice(img.pixels())),
        Image::Rgba16(img) => (4, DType::I32, cast_slice(img.pixels())),
        Image::RgbF32(img) => (3, DType::F32, cast_slice(img.pixels())),
        Image::RgbaF32(img) => (4, DType::F32, cast_slice(img.pixels())),
    }
}

impl Tensor {
    pub fn from_image(image: &Image) -> Result<Self> {
        let (channels, dtype, bytes) = pixels(image);
        let shape = [
            i64::from(image.height()),
            i64::from(image.width()),
            channels,
        ];
        let mut output = AtenTensor::create(Init::Empty, &shape, dtype, Device::Cpu)?;
        output.copy_pixels(0, bytes)?;
        Self::allocated(output)
    }

    pub fn from_video(images: &[&Image]) -> Result<Self> {
        let first = images.first().context("expected at least one image")?;
        let (channels, dtype, _) = pixels(first);
        let (height, width) = (first.height(), first.width());
        for image in &images[1..] {
            let (frame_channels, frame_dtype, _) = pixels(image);
            ensure!(
                image.height() == height
                    && image.width() == width
                    && frame_channels == channels
                    && frame_dtype == dtype,
                "video frames must have matching dimensions and pixel formats"
            );
        }
        let shape = [
            i64::try_from(images.len())?,
            i64::from(height),
            i64::from(width),
            channels,
        ];
        let mut output = AtenTensor::create(Init::Empty, &shape, dtype, Device::Cpu)?;
        for (index, image) in images.iter().enumerate() {
            let (_, _, bytes) = pixels(image);
            output.copy_pixels(index, bytes)?;
        }
        Self::allocated(output)
    }

    pub fn from_audio(audio: &Audio) -> Result<Self> {
        let shape = [i64::try_from(audio.len())?, i64::from(audio.channels())];
        Self::allocated(AtenTensor::load_bytes(
            cast_slice(audio.samples()),
            &shape,
            DType::F32,
            DType::F32,
            Device::Cpu,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use lightforest_media::{ColorInfo, ImageBuffer};

    use super::*;
    use crate::inference::tensor::ExecutionContext;

    fn values(t: &Tensor) -> Result<Vec<f64>> {
        ExecutionContext::default().acquire(t)?.values()
    }

    #[test]
    fn channel_order_and_raw_pixel_values_survive_conversion() -> Result<()> {
        let rgb = Image::Rgb8(ImageBuffer::new(
            2,
            1,
            vec![[1, 2, 3], [4, 5, 255]],
            ColorInfo::SRGB,
        )?);
        let gray = Image::Gray16(ImageBuffer::new(
            2,
            1,
            vec![32768, 65535],
            ColorInfo::UNKNOWN,
        )?);
        assert_eq!(
            values(&Tensor::from_image(&rgb)?)?,
            [1., 2., 3., 4., 5., 255.]
        );
        assert_eq!(values(&Tensor::from_image(&gray)?)?, [32768., 65535.]);
        let rgba = Image::RgbaF32(ImageBuffer::new(
            1,
            1,
            vec![[-1., 0.25, 2., 0.5]],
            ColorInfo::UNKNOWN,
        )?);
        assert_eq!(values(&Tensor::from_image(&rgba)?)?, [-1., 0.25, 2., 0.5]);
        Ok(())
    }

    #[test]
    fn video_owns_consecutive_frames_in_requested_order() -> Result<()> {
        let make =
            |pixel| ImageBuffer::new(1, 1, vec![pixel], ColorInfo::UNKNOWN).map(Image::Rgb16);
        let video = {
            let a = make([1000, 2, 65535])?;
            let b = make([4, 5, 6])?;
            Tensor::from_video(&[&b, &a, &b])?
        };
        assert_eq!(video.shape(), [3, 1, 1, 3]);
        assert_eq!(video.dtype().name(), "i32");
        assert_eq!(values(&video)?, [4., 5., 6., 1000., 2., 65535., 4., 5., 6.]);
        Ok(())
    }

    #[test]
    fn audio_owns_interleaved_samples() -> Result<()> {
        let mut sound = Audio::new(vec![0.25, -0.5, 1., -1.], 48000, 2)?;
        let tensor = Tensor::from_audio(&sound)?;
        sound.samples_mut().fill(0.);
        assert_eq!(tensor.shape(), [2, 2]);
        assert_eq!(values(&tensor)?, [0.25, -0.5, 1., -1.]);
        Ok(())
    }
}

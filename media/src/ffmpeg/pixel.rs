//! Pack native video frames into contiguous pixels, and the reverse.
use std::ptr;

use ffmpeg_sys_next::{
    self as sys, AVColorPrimaries as Primaries, AVColorRange as Range, AVColorSpace as Space,
    AVColorTransferCharacteristic as Transfer, AVPixelFormat,
    AVPixelFormat::{
        AV_PIX_FMT_GBRAPF32LE, AV_PIX_FMT_GBRPF32LE, AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY16LE,
        AV_PIX_FMT_NB, AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB48LE, AV_PIX_FMT_RGBA, AV_PIX_FMT_RGBA64LE,
    },
};

use super::Frame;
use super::error::check;
use crate::{ColorInfo, ColorPrimaries, ColorTransfer, Image, ImageBuffer, Result, error};

// Keep FFmpeg's C enums private, even in trait implementations.
macro_rules! tags {
    ($decode:ident, $encode:ident, $tag:ident, $native:ident, $($public:ident => $ffmpeg:ident),+ $(,)?) => {
        fn $decode(value: $native) -> $tag {
            match value {
                $($native::$ffmpeg => $tag::$public,)+
                _ => $tag::Unknown,
            }
        }

        fn $encode(value: $tag) -> $native {
            match value {
                $($tag::$public => $native::$ffmpeg,)+
            }
        }
    }
}

tags!(primaries, native_primaries, ColorPrimaries, Primaries,
    Unknown => AVCOL_PRI_UNSPECIFIED,
    Bt709 => AVCOL_PRI_BT709,
    Bt2020 => AVCOL_PRI_BT2020,
    DisplayP3 => AVCOL_PRI_SMPTE432,
);

tags!(transfer, native_transfer, ColorTransfer, Transfer,
    Unknown => AVCOL_TRC_UNSPECIFIED,
    Bt709 => AVCOL_TRC_BT709,
    Srgb => AVCOL_TRC_IEC61966_2_1,
    Linear => AVCOL_TRC_LINEAR,
    Pq => AVCOL_TRC_SMPTE2084,
    Hlg => AVCOL_TRC_ARIB_STD_B67,
);

fn color(frame: &Frame) -> ColorInfo {
    ColorInfo {
        primaries: primaries(frame.raw().color_primaries),
        transfer: transfer(frame.raw().color_trc),
    }
}

fn allocate(width: u32, height: u32, format: AVPixelFormat, color: ColorInfo) -> Result<Frame> {
    let mut frame = Frame::new()?;
    let raw = frame.raw_mut();
    raw.width = width.try_into().map_err(|_| error::OUT_OF_RANGE)?;
    raw.height = height.try_into().map_err(|_| error::OUT_OF_RANGE)?;
    raw.format = format as i32;
    raw.color_primaries = native_primaries(color.primaries);
    raw.color_trc = native_transfer(color.transfer);
    raw.colorspace = Space::AVCOL_SPC_RGB;
    raw.color_range = Range::AVCOL_RANGE_JPEG;
    frame.allocate()?;
    Ok(frame)
}

pub fn convert(src: Frame, format: AVPixelFormat, yuv: bool) -> Result<Frame> {
    let raw = src.raw();
    if raw.format == format as i32 && (yuv || raw.color_range != Range::AVCOL_RANGE_MPEG) {
        return Ok(src);
    }
    let mut dst = allocate(raw.width as u32, raw.height as u32, format, color(&src))?;
    // A layout change must leave the primaries and transfer function intact,
    // including tags without a public equivalent.
    dst.raw_mut().color_primaries = raw.color_primaries;
    dst.raw_mut().color_trc = raw.color_trc;
    if yuv {
        dst.raw_mut().colorspace = match color(&src).primaries {
            ColorPrimaries::Bt2020 => Space::AVCOL_SPC_BT2020_NCL,
            _ => Space::AVCOL_SPC_BT709,
        };
        dst.raw_mut().color_range = Range::AVCOL_RANGE_MPEG;
    }
    // SAFETY: Both frames have initialized buffers with the same dimensions.
    // The scaler is freed before either frame leaves scope.
    let status = unsafe {
        let context = sys::sws_alloc_context();
        if context.is_null() {
            return Err(error::OUT_OF_MEMORY);
        }
        let status = sys::sws_scale_frame(context, dst.raw_mut(), raw);
        sys::sws_freeContext(context);
        status
    };
    check("convert pixels", status)?;
    Ok(dst)
}

/// Only call with a video frame produced by the video decoder.
pub fn decode_image(mut frame: Frame) -> Result<Image> {
    let raw = frame.raw_mut();
    // ProRes can report reserved tags. A reserved value gives the scaler
    // no valid transfer function or primaries to use.
    if matches!(
        raw.color_trc,
        Transfer::AVCOL_TRC_RESERVED0 | Transfer::AVCOL_TRC_RESERVED
    ) {
        raw.color_trc = Transfer::AVCOL_TRC_UNSPECIFIED;
    }
    if matches!(
        raw.color_primaries,
        Primaries::AVCOL_PRI_RESERVED0 | Primaries::AVCOL_PRI_RESERVED
    ) {
        raw.color_primaries = Primaries::AVCOL_PRI_UNSPECIFIED;
    }
    if raw.width <= 0 || raw.height <= 0 || !(0..AV_PIX_FMT_NB as i32).contains(&raw.format) {
        return Err(error::invalid_data("invalid decoded image"));
    }
    // SAFETY: Only video decoders produce these frames. Their format is an
    // AVPixelFormat from this FFmpeg, bounded above by the binding's enum size.
    let desc = unsafe {
        sys::av_pix_fmt_desc_get(std::mem::transmute::<i32, AVPixelFormat>(raw.format)).as_ref()
    }
    .ok_or(error::unsupported("unknown pixel format"))?;
    let alpha = desc.flags & sys::AV_PIX_FMT_FLAG_ALPHA as u64 != 0;
    let float = desc.flags & sys::AV_PIX_FMT_FLAG_FLOAT as u64 != 0;
    let wide = desc.comp[0].depth > 8;
    let format = match (float, alpha, wide) {
        (true, true, _) => AV_PIX_FMT_GBRAPF32LE,
        (true, false, _) => AV_PIX_FMT_GBRPF32LE,
        (false, false, _)
            if desc.nb_components == 1 && desc.flags & sys::AV_PIX_FMT_FLAG_PAL as u64 == 0 =>
        {
            if wide {
                AV_PIX_FMT_GRAY16LE
            } else {
                AV_PIX_FMT_GRAY8
            }
        }
        (false, true, true) => AV_PIX_FMT_RGBA64LE,
        (false, true, false) => AV_PIX_FMT_RGBA,
        (false, false, true) => AV_PIX_FMT_RGB48LE,
        (false, false, false) => AV_PIX_FMT_RGB24,
    };
    unpack(convert(frame, format, false)?)
}

/// # Safety
/// The type must exactly match FORMAT in memory, contain no padding, and
/// accept all bit patterns. Only the packed scalar and array types below qualify.
unsafe trait Packed: Copy {
    const FORMAT: AVPixelFormat;
}

fn pack_buffer<P: Packed>(buffer: &ImageBuffer<P>) -> Result<Frame> {
    let mut frame = allocate(buffer.width(), buffer.height(), P::FORMAT, buffer.color())?;
    let raw = frame.raw_mut();
    for (y, row) in buffer.rows().enumerate() {
        // SAFETY: The destination has one full row of the same packed type.
        unsafe {
            ptr::copy_nonoverlapping(
                row.as_ptr().cast::<u8>(),
                raw.data[0].add(y * raw.linesize[0] as usize),
                size_of_val(row),
            )
        };
    }
    Ok(frame)
}

fn unpack_buffer<P: Packed>(frame: Frame) -> Result<ImageBuffer<P>> {
    let raw = frame.raw();
    let (width, height) = (raw.width as u32, raw.height as u32);
    let count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(error::OUT_OF_RANGE)?;
    let bytes = (width as usize)
        .checked_mul(size_of::<P>())
        .ok_or(error::OUT_OF_RANGE)?;
    if raw.format != P::FORMAT as i32
        || raw.data[0].is_null()
        || (raw.linesize[0].unsigned_abs() as usize) < bytes
    {
        return Err(error::invalid_data("invalid packed row"));
    }
    let mut pixels = Vec::<P>::new();
    pixels
        .try_reserve_exact(count)
        .map_err(|_| error::OUT_OF_MEMORY)?;
    // SAFETY: P matches the packed format and all bit patterns are valid.
    // Copy active pixels only, including when the input stride is negative.
    unsafe {
        for y in 0..height as usize {
            let source = raw.data[0].offset(y as isize * raw.linesize[0] as isize);
            let dest = pixels.as_mut_ptr().cast::<u8>().add(y * bytes);
            ptr::copy_nonoverlapping(source, dest, bytes);
        }
        pixels.set_len(count);
    }
    ImageBuffer::new(width, height, pixels, color(&frame))
}

// Keep each pixel layout and its FFmpeg representation in one place.
macro_rules! packed {
    ($($variant:ident($pixel:ty) => $format:ident, $method:ident);+ $(;)?) => {
        $(
            // SAFETY: These scalars and fixed-size arrays have the indicated
            // packed layout with no padding or invalid bit patterns.
            unsafe impl Packed for $pixel {
                const FORMAT: AVPixelFormat = $format;
            }
        )+

        pub fn pack(image: &Image) -> Result<Frame> {
            match image {
                $(Image::$variant(buffer) => pack_buffer(buffer)),+,
                Image::RgbF32(buffer) => pack_float(buffer),
                Image::RgbaF32(buffer) => pack_float(buffer),
            }
        }

        fn unpack(frame: Frame) -> Result<Image> {
            match frame.raw().format {
                $(code if code == $format as i32 => unpack_buffer(frame).map(Image::$variant)),+,
                code if code == AV_PIX_FMT_GBRPF32LE as i32 => unpack_float(frame).map(Image::RgbF32),
                code if code == AV_PIX_FMT_GBRAPF32LE as i32 => unpack_float(frame).map(Image::RgbaF32),
                _ => Err(error::unsupported("non-packed image")),
            }
        }

        impl Image {
            $(
                /// Convert pixel storage, retaining primaries and transfer function.
                pub fn $method(self) -> Result<ImageBuffer<$pixel>> {
                    if let Self::$variant(buffer) = self {
                        return Ok(buffer);
                    }
                    unpack_buffer(convert(pack(&self)?, $format, false)?)
                }
            )+
        }
    }
}

packed! {
    Gray8(u8) => AV_PIX_FMT_GRAY8, into_gray8;
    Gray16(u16) => AV_PIX_FMT_GRAY16LE, into_gray16;
    Rgb8([u8; 3]) => AV_PIX_FMT_RGB24, into_rgb8;
    Rgba8([u8; 4]) => AV_PIX_FMT_RGBA, into_rgba8;
    Rgb16([u16; 3]) => AV_PIX_FMT_RGB48LE, into_rgb16;
    Rgba16([u16; 4]) => AV_PIX_FMT_RGBA64LE, into_rgba16;
}

// libswscale writes floating-point color in separate G, B, R, A arrays.
// Only the codec boundary sees that layout.
const RGB_TO_GBR: [usize; 4] = [2, 0, 1, 3];

fn pack_float<const N: usize>(buffer: &ImageBuffer<[f32; N]>) -> Result<Frame> {
    let format = match N {
        3 => AV_PIX_FMT_GBRPF32LE,
        4 => AV_PIX_FMT_GBRAPF32LE,
        _ => return Err(error::unsupported("float channel count")),
    };
    let mut frame = allocate(buffer.width(), buffer.height(), format, buffer.color())?;
    let raw = frame.raw_mut();
    for (channel, &plane) in RGB_TO_GBR.iter().take(N).enumerate() {
        for (y, row) in buffer.rows().enumerate() {
            // SAFETY: The fresh planar allocation holds a full row of f32
            // components for each of the N channels.
            let dest = unsafe {
                raw.data[plane]
                    .add(y * raw.linesize[plane] as usize)
                    .cast::<f32>()
            };
            for (x, pixel) in row.iter().enumerate() {
                // SAFETY: x lies within the initialized row allocation.
                unsafe { dest.add(x).write_unaligned(pixel[channel]) };
            }
        }
    }
    Ok(frame)
}

fn unpack_float<const N: usize>(frame: Frame) -> Result<ImageBuffer<[f32; N]>> {
    let raw = frame.raw();
    let width = raw.width as usize;
    let height = raw.height as usize;
    let count = width.checked_mul(height).ok_or(error::OUT_OF_RANGE)?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(count)
        .map_err(|_| error::OUT_OF_MEMORY)?;
    pixels.resize(count, [0.0; N]);
    for (channel, &plane) in RGB_TO_GBR.iter().take(N).enumerate() {
        let stride = raw.linesize[plane] as isize;
        if raw.data[plane].is_null() || stride.unsigned_abs() / size_of::<f32>() < width {
            return Err(error::invalid_data("invalid float row"));
        }
        for (y, row) in pixels.chunks_exact_mut(width).enumerate() {
            // SAFETY: The decoded planar frame has height rows of width floats.
            let src = unsafe { raw.data[plane].offset(y as isize * stride).cast::<f32>() };
            for (x, pixel) in row.iter_mut().enumerate() {
                // SAFETY: x lies within the active samples of this row.
                pixel[channel] = unsafe { src.add(x).read_unaligned() };
            }
        }
    }
    ImageBuffer::new(raw.width as u32, raw.height as u32, pixels, color(&frame))
}

impl Image {
    /// Convert to RGB floats, retaining the source transfer function.
    pub fn into_rgb_f32(self) -> Result<ImageBuffer<[f32; 3]>> {
        if let Self::RgbF32(buffer) = self {
            return Ok(buffer);
        }
        unpack_float(convert(pack(&self)?, AV_PIX_FMT_GBRPF32LE, false)?)
    }

    /// Convert to RGBA floats, retaining the source transfer function.
    pub fn into_rgba_f32(self) -> Result<ImageBuffer<[f32; 4]>> {
        if let Self::RgbaF32(buffer) = self {
            return Ok(buffer);
        }
        unpack_float(convert(pack(&self)?, AV_PIX_FMT_GBRAPF32LE, false)?)
    }
}

use ffmpeg_sys_next::{
    AVColorPrimaries, AVColorRange, AVColorSpace, AVColorTransferCharacteristic, AVPixelFormat,
};

use crate::{Error, error};

/// CPU formats with addressable rows. Multi-byte components are little endian.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelFormat(AVPixelFormat);

macro_rules! pixels {
    ($($name:ident = $value:ident),+ $(,)?) => {
        impl PixelFormat {
            $(pub const $name: Self = Self(AVPixelFormat::$value);)+
        }
        pub fn pixel_format(code: i32) -> Result<PixelFormat, Error> {
            $(if code == AVPixelFormat::$value as i32 {return Ok(PixelFormat::$name);})+
            Err(error::unsupported("CPU pixel format"))
        }
    };
}

pixels! {
    RGB8 = AV_PIX_FMT_RGB24, RGBA8 = AV_PIX_FMT_RGBA,
    BGR8 = AV_PIX_FMT_BGR24, BGRA8 = AV_PIX_FMT_BGRA,
    GRAY8 = AV_PIX_FMT_GRAY8, GRAY16 = AV_PIX_FMT_GRAY16LE,
    RGB16 = AV_PIX_FMT_RGB48LE, RGBA16 = AV_PIX_FMT_RGBA64LE,
    RGBF32 = AV_PIX_FMT_RGBF32LE, RGBAF32 = AV_PIX_FMT_RGBAF32LE,
    GBRP = AV_PIX_FMT_GBRP, GBRPF32 = AV_PIX_FMT_GBRPF32LE,
    YUV420P = AV_PIX_FMT_YUV420P, YUV422P = AV_PIX_FMT_YUV422P,
    YUV444P = AV_PIX_FMT_YUV444P, YUVA420P = AV_PIX_FMT_YUVA420P,
    YUVJ420P = AV_PIX_FMT_YUVJ420P, YUVJ422P = AV_PIX_FMT_YUVJ422P,
    YUVJ444P = AV_PIX_FMT_YUVJ444P, YUYV422 = AV_PIX_FMT_YUYV422,
    YUV420P10 = AV_PIX_FMT_YUV420P10LE, YUV422P10 = AV_PIX_FMT_YUV422P10LE,
    YUV444P10 = AV_PIX_FMT_YUV444P10LE, YUV420P12 = AV_PIX_FMT_YUV420P12LE,
    NV12 = AV_PIX_FMT_NV12, NV21 = AV_PIX_FMT_NV21, P010 = AV_PIX_FMT_P010LE,
}

pub fn native(format: PixelFormat) -> AVPixelFormat {
    format.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Component {
    pub plane: usize,
    pub offset: usize,
    pub step: usize,
    pub shift: u8,
    pub depth: u8,
}

impl PixelFormat {
    fn descriptor(self) -> &'static ffmpeg_sys_next::AVPixFmtDescriptor {
        // SAFETY: All PixelFormat constants name software formats with static descriptors.
        unsafe { &*ffmpeg_sys_next::av_pix_fmt_desc_get(self.0) }
    }

    /// Components can share a plane, as the two chroma components do in NV12.
    pub fn plane_count(self) -> usize {
        self.components().map(|c| c.plane + 1).max().unwrap_or(0)
    }

    /// Horizontal and vertical spacing of chroma samples in luma pixels.
    pub fn chroma_subsampling(self) -> (u32, u32) {
        let d = self.descriptor();
        (1 << d.log2_chroma_w, 1 << d.log2_chroma_h)
    }

    /// Components in logical channel order. Offsets and steps are in bytes.
    pub fn components(self) -> impl ExactSizeIterator<Item = Component> {
        let d = self.descriptor();
        d.comp[..d.nb_components as usize]
            .iter()
            .map(|c| Component {
                plane: c.plane as usize,
                offset: c.offset as usize,
                step: c.step as usize,
                shift: c.shift as u8,
                depth: c.depth as u8,
            })
    }
}

// Preserve even the color tags that have no named Lightforest constant.
macro_rules! tags {
    ($name:ident, $raw:ident, $($tag:ident = $value:ident),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name($raw);
        impl $name {
            $(pub const $tag: Self = Self($raw::$value);)+
        }
    };
}

tags!(
    ColorPrimaries,
    AVColorPrimaries,
    UNKNOWN = AVCOL_PRI_UNSPECIFIED,
    BT709 = AVCOL_PRI_BT709,
    BT2020 = AVCOL_PRI_BT2020,
    DISPLAY_P3 = AVCOL_PRI_SMPTE432
);
tags!(
    ColorTransfer,
    AVColorTransferCharacteristic,
    UNKNOWN = AVCOL_TRC_UNSPECIFIED,
    BT709 = AVCOL_TRC_BT709,
    SRGB = AVCOL_TRC_IEC61966_2_1,
    LINEAR = AVCOL_TRC_LINEAR,
    PQ = AVCOL_TRC_SMPTE2084,
    HLG = AVCOL_TRC_ARIB_STD_B67
);
tags!(
    ColorSpace,
    AVColorSpace,
    UNKNOWN = AVCOL_SPC_UNSPECIFIED,
    RGB = AVCOL_SPC_RGB,
    BT709 = AVCOL_SPC_BT709,
    BT601 = AVCOL_SPC_SMPTE170M,
    BT2020_NCL = AVCOL_SPC_BT2020_NCL,
    BT2020_CL = AVCOL_SPC_BT2020_CL
);
tags!(
    ColorRange,
    AVColorRange,
    UNKNOWN = AVCOL_RANGE_UNSPECIFIED,
    FULL = AVCOL_RANGE_JPEG,
    LIMITED = AVCOL_RANGE_MPEG
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorInfo {
    pub primaries: ColorPrimaries,
    pub transfer: ColorTransfer,
    pub matrix: ColorSpace,
    pub range: ColorRange,
}

impl ColorInfo {
    pub const UNKNOWN: Self = Self {
        primaries: ColorPrimaries::UNKNOWN,
        transfer: ColorTransfer::UNKNOWN,
        matrix: ColorSpace::UNKNOWN,
        range: ColorRange::UNKNOWN,
    };
    pub const SRGB: Self = Self {
        primaries: ColorPrimaries::BT709,
        transfer: ColorTransfer::SRGB,
        matrix: ColorSpace::RGB,
        range: ColorRange::FULL,
    };
}

pub fn color(
    p: AVColorPrimaries,
    t: AVColorTransferCharacteristic,
    m: AVColorSpace,
    r: AVColorRange,
) -> ColorInfo {
    ColorInfo {
        primaries: ColorPrimaries(p),
        transfer: ColorTransfer(t),
        matrix: ColorSpace(m),
        range: ColorRange(r),
    }
}
pub fn tags(
    info: ColorInfo,
) -> (
    AVColorPrimaries,
    AVColorTransferCharacteristic,
    AVColorSpace,
    AVColorRange,
) {
    (
        info.primaries.0,
        info.transfer.0,
        info.matrix.0,
        info.range.0,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageFormat {
    pub pixels: PixelFormat,
    pub color: ColorInfo,
}
impl ImageFormat {
    pub const SRGB8: Self = Self {
        pixels: PixelFormat::RGB8,
        color: ColorInfo::SRGB,
    };
    pub const SRGBA8: Self = Self {
        pixels: PixelFormat::RGBA8,
        color: ColorInfo::SRGB,
    };
}

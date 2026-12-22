/// Color tags on full-range RGB and grayscale pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColorInfo {
    pub primaries: ColorPrimaries,
    pub transfer: ColorTransfer,
}

impl ColorInfo {
    pub const UNKNOWN: Self = Self {
        primaries: ColorPrimaries::Unknown,
        transfer: ColorTransfer::Unknown,
    };
    pub const SRGB: Self = Self {
        primaries: ColorPrimaries::Bt709,
        transfer: ColorTransfer::Srgb,
    };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorPrimaries {
    #[default]
    Unknown,
    Bt709,
    Bt2020,
    DisplayP3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorTransfer {
    #[default]
    Unknown,
    Bt709,
    Srgb,
    Linear,
    Pq,
    Hlg,
}

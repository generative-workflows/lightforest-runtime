use super::{ColorInfo, ImageBuffer};

/// An owned image with a runtime pixel layout.
///
/// Match on the variant to access typed pixels directly. The `into_*` methods
/// convert the layout when needed, keeping the existing color transfer function.
#[derive(Clone, Debug, PartialEq)]
pub enum Image {
    Gray8(ImageBuffer<u8>),
    Gray16(ImageBuffer<u16>),
    Rgb8(ImageBuffer<[u8; 3]>),
    Rgba8(ImageBuffer<[u8; 4]>),
    Rgb16(ImageBuffer<[u16; 3]>),
    Rgba16(ImageBuffer<[u16; 4]>),
    RgbF32(ImageBuffer<[f32; 3]>),
    RgbaF32(ImageBuffer<[f32; 4]>),
}

impl Image {
    pub fn width(&self) -> u32 {
        self.properties().0
    }

    pub fn height(&self) -> u32 {
        self.properties().1
    }

    pub fn color(&self) -> ColorInfo {
        self.properties().2
    }

    fn properties(&self) -> (u32, u32, ColorInfo) {
        fn of<P>(image: &ImageBuffer<P>) -> (u32, u32, ColorInfo) {
            (image.width(), image.height(), image.color())
        }

        match self {
            Self::Gray8(image) => of(image),
            Self::Gray16(image) => of(image),
            Self::Rgb8(image) => of(image),
            Self::Rgba8(image) => of(image),
            Self::Rgb16(image) => of(image),
            Self::Rgba16(image) => of(image),
            Self::RgbF32(image) => of(image),
            Self::RgbaF32(image) => of(image),
        }
    }
}

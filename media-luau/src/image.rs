use std::sync::Arc;

use bytemuck::cast_slice;
use lightforest_media::{
    ColorInfo, ColorPrimaries, ColorTransfer, Image as Pixels, ImageBuffer, image,
};
use lightforest_runtime::mlua::{
    AnyUserData, Buffer, Error, Lua, MetaMethod, Result, Table, UserData, UserDataFields,
    UserDataMethods,
};

use crate::io::{Count, Source, read_buffer};

/// Immutable pixels shared with other native libraries.
pub struct Image(pub Arc<Pixels>);

impl From<Pixels> for Image {
    fn from(pixels: Pixels) -> Self {
        Self(Arc::new(pixels))
    }
}

const PRIMARIES: &[(&str, ColorPrimaries)] = &[
    ("unknown", ColorPrimaries::Unknown),
    ("bt709", ColorPrimaries::Bt709),
    ("bt2020", ColorPrimaries::Bt2020),
    ("displayP3", ColorPrimaries::DisplayP3),
];

const TRANSFERS: &[(&str, ColorTransfer)] = &[
    ("unknown", ColorTransfer::Unknown),
    ("bt709", ColorTransfer::Bt709),
    ("srgb", ColorTransfer::Srgb),
    ("linear", ColorTransfer::Linear),
    ("pq", ColorTransfer::Pq),
    ("hlg", ColorTransfer::Hlg),
];

fn tag_name<T: PartialEq>(tags: &[(&'static str, T)], value: T) -> &'static str {
    tags.iter()
        .find(|(_, tag)| *tag == value)
        .map_or("unknown", |(name, _)| name)
}

fn color_tag<T: Copy>(color: &Table, key: &str, tags: &[(&str, T)]) -> Result<T> {
    let name: String = color.raw_get(key)?;
    tags.iter()
        .find(|(tag, _)| *tag == name)
        .map(|(_, tag)| *tag)
        .ok_or_else(|| Error::runtime(format!("unknown color {key}: {name}")))
}

fn color_info(table: Option<Table>) -> Result<ColorInfo> {
    let Some(color) = table else {
        return Ok(ColorInfo::UNKNOWN);
    };
    Ok(ColorInfo {
        primaries: color_tag(&color, "primaries", PRIMARIES)?,
        transfer: color_tag(&color, "transfer", TRANSFERS)?,
    })
}

// Keep the Luau name, storage type and conversion in one exhaustive list.
macro_rules! formats {
    ($($name:literal => $variant:ident, $convert:ident;)+) => {
        impl Image {
            fn format(&self) -> &'static str {
                match self.0.as_ref() {
                    $(Pixels::$variant(_) => $name,)+
                }
            }

            fn bytes(&self) -> &[u8] {
                match self.0.as_ref() {
                    $(Pixels::$variant(img) => cast_slice(img.pixels()),)+
                }
            }

            fn from_buffer(
                bytes: Buffer,
                width: u32,
                height: u32,
                format: &str,
                color: ColorInfo,
            ) -> Result<Self> {
                let pixels = match format {
                    $($name => {
                        let pixels = read_buffer(bytes)?;
                        let image = ImageBuffer::new(width, height, pixels, color)
                            .map_err(Error::external)?;
                        Pixels::$variant(image)
                    },)+
                    _ => return Err(Error::runtime("unknown pixel format")),
                };
                Ok(Self::from(pixels))
            }

            fn convert(&self, format: &str) -> Result<Self> {
                let pixels = match format {
                    $($name => {
                        let image = self.0.as_ref().clone().$convert().map_err(Error::external)?;
                        Pixels::$variant(image)
                    },)+
                    _ => return Err(Error::runtime("unknown pixel format")),
                };
                Ok(Self::from(pixels))
            }
        }
    };
}

formats! {
    "gray8" => Gray8, into_gray8;
    "gray16" => Gray16, into_gray16;
    "rgb8" => Rgb8, into_rgb8;
    "rgba8" => Rgba8, into_rgba8;
    "rgb16" => Rgb16, into_rgb16;
    "rgba16" => Rgba16, into_rgba16;
    "rgbf32" => RgbF32, into_rgb_f32;
    "rgbaf32" => RgbaF32, into_rgba_f32;
}

impl UserData for Image {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "Image");
        fields.add_field_method_get("width", |_, img| Ok(img.0.width()));
        fields.add_field_method_get("height", |_, img| Ok(img.0.height()));
        fields.add_field_method_get("format", |_, img| Ok(img.format()));
        fields.add_field_method_get("color", |lua, img| {
            let tags = img.0.color();
            let color = lua.create_table()?;
            color.set("primaries", tag_name(PRIMARIES, tags.primaries))?;
            color.set("transfer", tag_name(TRANSFERS, tags.transfer))?;
            color.set_readonly(true);
            Ok(color)
        });
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("toBuffer", |lua, img, ()| lua.create_buffer(img.bytes()));
        methods.add_function("convert", |lua, (this, format): (AnyUserData, String)| {
            let img = this.borrow::<Image>()?;
            if img.format() == format {
                return Ok(this.clone());
            }
            lua.create_userdata(img.convert(&format)?)
        });
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let module = lua.create_table()?;
    module.set(
        "decode",
        lua.create_function(|_, Source(input)| {
            image::decode(input)
                .map(Image::from)
                .map_err(Error::external)
        })?,
    )?;
    type Args = (Buffer, Count<u32>, Count<u32>, String, Option<Table>);
    module.set(
        "fromBuffer",
        lua.create_function(
            |_, (bytes, Count(width), Count(height), format, color): Args| {
                Image::from_buffer(bytes, width, height, &format, color_info(color)?)
            },
        )?,
    )?;
    Ok(module)
}

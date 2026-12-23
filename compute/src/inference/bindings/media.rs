use lightforest_media_luau::{Audio, Image};
use lightforest_runtime::mlua::{Error, Lua, Result, Table, UserDataRef, Value};

use crate::inference::tensor::Tensor;

pub fn register(lua: &Lua, native: &Table) -> Result<()> {
    native.set(
        "fromImage",
        lua.create_function(|_, image: UserDataRef<Image>| {
            Tensor::from_image(&image.0).map_err(Error::external)
        })?,
    )?;
    native.set(
        "fromVideo",
        lua.create_function(|_, video: Table| {
            // Vec's default table conversion stops at the first missing frame.
            let count = video.pairs::<Value, Value>().count();
            let frames = (1..=count)
                .map(|i| video.raw_get::<UserDataRef<Image>>(i))
                .collect::<Result<Vec<_>>>()?;
            let images: Vec<_> = frames.iter().map(|frame| frame.0.as_ref()).collect();
            Tensor::from_video(&images).map_err(Error::external)
        })?,
    )?;
    native.set(
        "fromAudio",
        lua.create_function(|_, audio: UserDataRef<Audio>| {
            Tensor::from_audio(&audio.0).map_err(Error::external)
        })?,
    )?;
    Ok(())
}

use super::streams::{AudioReader, VideoReader};
use crate::io::Count;
use lightforest_capture::{
    self as capture, AudioFormat, AudioRange, AudioRequest, Camera, DeviceInfo, Microphone,
    VideoFormat, VideoRequest,
};
use lightforest_runtime::mlua::{
    Error, Lua, Result, Table, UserData, UserDataFields, UserDataMethods,
};

struct CameraDevice(Camera);
struct MicrophoneDevice(Microphone);

fn fields<T: 'static>(fields: &mut impl UserDataFields<T>, info: fn(&T) -> &DeviceInfo) {
    fields.add_field_method_get("id", move |_, device| Ok(info(device).id.clone()));
    fields.add_field_method_get("name", move |_, device| Ok(info(device).name.clone()));
    fields.add_field_method_get("description", move |_, device| {
        Ok(info(device).description.clone())
    });
    fields.add_field_method_get("isDefault", move |_, device| Ok(info(device).is_default));
}

fn video_format(lua: &Lua, format: VideoFormat) -> Result<Table> {
    let row = lua.create_table()?;
    row.set("width", format.width)?;
    row.set("height", format.height)?;
    row.set("fps", format.fps)?;
    row.set_readonly(true);
    Ok(row)
}

fn audio_format(lua: &Lua, format: AudioFormat) -> Result<Table> {
    let row = lua.create_table()?;
    row.set("channels", format.channels)?;
    row.set("sampleRate", format.sample_rate)?;
    row.set_readonly(true);
    Ok(row)
}

fn audio_range(lua: &Lua, format: AudioRange) -> Result<Table> {
    let row = lua.create_table()?;
    row.set("channels", format.channels)?;
    row.set("minSampleRate", format.min_sample_rate)?;
    row.set("maxSampleRate", format.max_sample_rate)?;
    row.set_readonly(true);
    Ok(row)
}

impl UserData for CameraDevice {
    fn add_fields<F: UserDataFields<Self>>(f: &mut F) {
        fields(f, |device| device.0.info());
        f.add_field_method_get("defaultFormat", |lua, device| {
            video_format(lua, device.0.default_format())
        });
    }

    fn add_methods<M: UserDataMethods<Self>>(m: &mut M) {
        m.add_async_method("open", |_, device, options: Option<Table>| async move {
            let mut request = VideoRequest::default();
            if let Some(fields) = options {
                for pair in fields.pairs::<String, Count<u32>>() {
                    let (name, Count(value)) = pair?;
                    match name.as_str() {
                        "width" => request.width = Some(value),
                        "height" => request.height = Some(value),
                        "fps" => request.fps = Some(value),
                        _ => return Err(Error::runtime(format!("unknown camera option: {name}"))),
                    }
                }
            }
            device
                .0
                .open(request)
                .await
                .map(VideoReader)
                .map_err(Error::external)
        });
        m.add_method("formats", |lua, device, ()| {
            device
                .0
                .formats()
                .iter()
                .map(|mode| video_format(lua, *mode))
                .collect::<Result<Vec<_>>>()
        });
    }
}

impl UserData for MicrophoneDevice {
    fn add_fields<F: UserDataFields<Self>>(f: &mut F) {
        fields(f, |device| device.0.info());
        f.add_field_method_get("defaultFormat", |lua, device| {
            audio_format(lua, device.0.default_format())
        });
    }

    fn add_methods<M: UserDataMethods<Self>>(m: &mut M) {
        m.add_async_method("open", |_, device, options: Option<Table>| async move {
            let mut request = AudioRequest::default();
            if let Some(fields) = options {
                for pair in fields.pairs::<String, Count<u32>>() {
                    let (name, Count(value)) = pair?;
                    match name.as_str() {
                        "channels" => {
                            request.channels = Some(value.try_into().map_err(Error::external)?)
                        }
                        "sampleRate" => request.sample_rate = Some(value),
                        _ => {
                            return Err(Error::runtime(format!(
                                "unknown microphone option: {name}"
                            )));
                        }
                    }
                }
            }
            device
                .0
                .open(request)
                .await
                .map(AudioReader)
                .map_err(Error::external)
        });
        m.add_method("formats", |lua, device, ()| {
            device
                .0
                .formats()
                .iter()
                .map(|mode| audio_range(lua, *mode))
                .collect::<Result<Vec<_>>>()
        });
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let module = lua.create_table()?;
    module.set(
        "cameras",
        lua.create_async_function(|_, ()| async move {
            Ok(capture::cameras()
                .await
                .map_err(Error::external)?
                .into_iter()
                .map(CameraDevice)
                .collect::<Vec<_>>())
        })?,
    )?;
    module.set(
        "microphones",
        lua.create_async_function(|_, ()| async move {
            Ok(capture::microphones()
                .await
                .map_err(Error::external)?
                .into_iter()
                .map(MicrophoneDevice)
                .collect::<Vec<_>>())
        })?,
    )?;
    Ok(module)
}

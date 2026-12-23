use std::time::Instant;

use futures_lite::future::yield_now;
use lightforest_capture::{
    AudioFormat, AudioStream, BufferedAudioStream, BufferedVideoStream, CapturedAudio, CloseHandle,
    VideoFormat, VideoFrame, VideoStream,
};
use lightforest_runtime::mlua::{
    AnyUserData, Error, IntoLua, Lua, Result, Table, UserDataFields, UserDataMethods, UserDataRef,
    Value,
};

use crate::io::Count;
use crate::{Audio, Image};

struct Epoch(Instant);

fn seconds(lua: &Lua, timestamp: Instant) -> f64 {
    timestamp
        .duration_since(
            lua.app_data_ref::<Epoch>()
                .expect("capture library installed its clock")
                .0,
        )
        .as_secs_f64()
}

fn frame(lua: &Lua, picture: VideoFrame) -> Result<Table> {
    let frame = lua.create_table()?;
    frame.set("image", Image::from(picture.image))?;
    frame.set("timestamp", seconds(lua, picture.timestamp))?;
    frame.set("sequence", picture.sequence)?;
    frame.set_readonly(true);
    Ok(frame)
}

fn audio(lua: &Lua, capture: CapturedAudio) -> (Audio, f64, u64) {
    (
        Audio(capture.audio),
        seconds(lua, capture.timestamp),
        capture.first_sample,
    )
}

// A suspended read borrows the reader exclusively. Other coroutines can
// still inspect its format and interrupt the read through this userdata.
struct StreamInfo<F> {
    format: F,
    handle: CloseHandle,
}

fn stream<F: 'static, T: 'static>(
    lua: &Lua,
    format: F,
    handle: CloseHandle,
    reader: T,
) -> Result<Value> {
    let value = lua.create_any_userdata(reader)?;
    value.set_user_value(lua.create_any_userdata(StreamInfo { format, handle })?)?;
    Ok(Value::UserData(value))
}

fn format<F: Copy + 'static>(stream: AnyUserData) -> Result<F> {
    Ok(stream.user_value::<UserDataRef<StreamInfo<F>>>()?.format)
}

fn close<F: 'static>(_: &Lua, stream: AnyUserData) -> Result<()> {
    stream
        .user_value::<UserDataRef<StreamInfo<F>>>()?
        .handle
        .close();
    Ok(())
}

pub struct VideoReader(pub VideoStream);

impl IntoLua for VideoReader {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        stream(lua, self.0.format(), self.0.close_handle(), self.0)
    }
}

pub struct AudioReader(pub AudioStream);

impl IntoLua for AudioReader {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        stream(lua, self.0.format(), self.0.close_handle(), self.0)
    }
}

// Register common operations on each concrete userdata type. Only raw
// readers have buffered(), and only buffered video has readLatest().
macro_rules! video_methods {
    ($m:ident) => {
        $m.add_field_function_get("width", |_, s| Ok(format::<VideoFormat>(s)?.width));
        $m.add_field_function_get("height", |_, s| Ok(format::<VideoFormat>(s)?.height));
        $m.add_field_function_get("fps", |_, s| Ok(format::<VideoFormat>(s)?.fps));
        $m.add_function("close", close::<VideoFormat>);
        $m.add_method_mut("tryRead", |lua, s, ()| {
            s.try_read()
                .map_err(Error::external)?
                .map(|picture| frame(lua, picture))
                .transpose()
        });
        $m.add_async_method_mut("read", |lua, mut s, ()| async move {
            yield_now().await;
            frame(&lua, s.read().await.map_err(Error::external)?)
        });
    };
}

macro_rules! audio_methods {
    ($m:ident) => {
        $m.add_field_function_get("sampleRate", |_, s| {
            Ok(format::<AudioFormat>(s)?.sample_rate)
        });
        $m.add_field_function_get("channels", |_, s| Ok(format::<AudioFormat>(s)?.channels));
        $m.add_function("close", close::<AudioFormat>);
        $m.add_method_mut("tryRead", |lua, s, Count(n)| {
            Ok(match s.try_read(n).map_err(Error::external)? {
                Some(capture) => {
                    let (samples, time, index) = audio(lua, capture);
                    (Some(samples), Some(time), Some(index))
                }
                None => (None, None, None),
            })
        });
        $m.add_async_method_mut("read", |lua, mut s, Count(n)| async move {
            yield_now().await;
            Ok(audio(&lua, s.read(n).await.map_err(Error::external)?))
        });
    };
}

pub fn initialize(lua: &Lua) -> Result<()> {
    lua.set_app_data(Epoch(Instant::now()));
    lua.register_userdata_type::<VideoStream>(|methods| {
        video_methods!(methods);
        methods.add_function(
            "buffered",
            |lua, (raw, Count(n)): (AnyUserData, Count<usize>)| {
                let reader = raw
                    .take::<VideoStream>()?
                    .buffered(n)
                    .map_err(Error::external)?;
                stream(lua, reader.format(), reader.close_handle(), reader)
            },
        );
    })?;
    lua.register_userdata_type::<BufferedVideoStream>(|methods| {
        video_methods!(methods);
        methods.add_async_method_mut("readLatest", |lua, mut reader, ()| async move {
            yield_now().await;
            frame(&lua, reader.read_latest().await.map_err(Error::external)?)
        });
    })?;
    lua.register_userdata_type::<AudioStream>(|methods| {
        audio_methods!(methods);
        methods.add_function(
            "buffered",
            |lua, (raw, Count(n)): (AnyUserData, Count<usize>)| {
                let reader = raw
                    .take::<AudioStream>()?
                    .buffered(n)
                    .map_err(Error::external)?;
                stream(lua, reader.format(), reader.close_handle(), reader)
            },
        );
    })?;
    lua.register_userdata_type::<BufferedAudioStream>(|methods| {
        audio_methods!(methods);
    })
}

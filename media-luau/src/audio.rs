use std::io::Cursor;

use bytemuck::cast_slice;
use lightforest_media::{Audio as Samples, AudioFormat, AudioReader, AudioWriter, audio};
use lightforest_runtime::mlua::{
    AnyUserData, Buffer, Error, Lua, MetaMethod, Result, Table, UserData, UserDataFields,
    UserDataMethods, UserDataRef,
};

use crate::io::{Count, Input, Source, read_buffer};

/// Immutable interleaved samples that other native libraries can borrow.
pub struct Audio(pub Samples);

struct Reader(AudioReader<Input>);
struct Writer(AudioWriter<Cursor<Vec<u8>>>);

impl UserData for Audio {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "Audio");
        fields.add_field_method_get("sampleRate", |_, audio| Ok(audio.0.sample_rate()));
        fields.add_field_method_get("channels", |_, audio| Ok(audio.0.channels()));
        fields.add_field_method_get("duration", |_, audio| Ok(audio.0.duration()));
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_meta_method(MetaMethod::Len, |_, audio, ()| Ok(audio.0.len()));
        methods.add_method("toBuffer", |lua, audio, ()| {
            lua.create_buffer(cast_slice(audio.0.samples()))
        });
    }
}

impl UserData for Reader {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "AudioReader");
        fields.add_field_method_get("sampleRate", |_, reader| Ok(reader.0.sample_rate()));
        fields.add_field_method_get("channels", |_, reader| Ok(reader.0.channels()));
        fields.add_field_method_get("duration", |_, reader| Ok(reader.0.duration()));
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method_mut("read", |_, reader, Count(count)| {
            reader.0.read(count).map(Audio).map_err(Error::external)
        });
        methods.add_method_mut("seek", |_, reader, seconds| {
            reader.0.seek(seconds).map_err(Error::external)
        });
        methods.add_method("timestamp", |_, reader, ()| Ok(reader.0.timestamp()));
    }
}

impl UserData for Writer {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "AudioWriter");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method_mut("write", |_, writer, block: UserDataRef<Audio>| {
            writer.0.write(&block.0).map_err(Error::external)
        });
        methods.add_function("finish", |lua, writer: AnyUserData| {
            let output = writer
                .take::<Writer>()?
                .0
                .finish()
                .map_err(Error::external)?;
            lua.create_buffer(output.into_inner())
        });
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let module = lua.create_table()?;
    module.set(
        "decode",
        lua.create_function(|_, Source(input)| {
            audio::decode(input).map(Audio).map_err(Error::external)
        })?,
    )?;
    type Args = (Buffer, Count<u32>, Count<u16>);
    module.set(
        "fromBuffer",
        lua.create_function(|_, (bytes, Count(rate), Count(channels)): Args| {
            Samples::new(read_buffer(bytes)?, rate, channels)
                .map(Audio)
                .map_err(Error::external)
        })?,
    )?;
    module.set(
        "reader",
        lua.create_function(|_, Source(input)| {
            AudioReader::new(input).map(Reader).map_err(Error::external)
        })?,
    )?;
    module.set(
        "writer",
        lua.create_function(|_, name: String| {
            let format = match name.as_str() {
                "wav" => AudioFormat::Wav,
                "flac" => AudioFormat::Flac,
                "mp3" => AudioFormat::Mp3,
                "aac" => AudioFormat::Aac,
                "opus" => AudioFormat::Opus,
                _ => return Err(Error::runtime("unknown audio format")),
            };
            AudioWriter::new(Cursor::default(), format)
                .map(Writer)
                .map_err(Error::external)
        })?,
    )?;
    Ok(module)
}

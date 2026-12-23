use std::io::Cursor;

use lightforest_media::{IndexedVideo, Video, VideoFormat, VideoReader, VideoWriter, video};
use lightforest_runtime::mlua::{
    AnyUserData, Error, Lua, MetaMethod, Result, Table, UserData, UserDataFields, UserDataMethods,
    UserDataRef, Value,
};

use crate::Image;
use crate::io::{Count, Input, Source};

struct Reader(VideoReader<Input>);
struct Indexed(IndexedVideo<Input>);

fn images(video: Video) -> Vec<Image> {
    video.into_iter().map(Image::from).collect()
}

impl UserData for Reader {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "VideoReader");
        fields.add_field_method_get("width", |_, reader| Ok(reader.0.width()));
        fields.add_field_method_get("height", |_, reader| Ok(reader.0.height()));
        fields.add_field_method_get("duration", |_, reader| Ok(reader.0.duration()));
        fields.add_field_method_get("avgFps", |_, reader| Ok(reader.0.avg_fps()));
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method_mut("read", |_, reader, ()| {
            Ok(reader.0.read().map_err(Error::external)?.map(Image::from))
        });
        methods.add_method_mut("seek", |_, reader, seconds| {
            reader.0.seek(seconds).map_err(Error::external)
        });
        methods.add_method("timestamp", |_, reader, ()| Ok(reader.0.timestamp()));
        methods.add_function("intoIndexed", |_, reader: AnyUserData| {
            reader
                .take::<Reader>()?
                .0
                .into_indexed()
                .map(Indexed)
                .map_err(Error::external)
        });
    }
}

fn index(Count(n): Count<usize>) -> Result<usize> {
    n.checked_sub(1)
        .ok_or_else(|| Error::runtime("frame indices start at one"))
}

impl UserData for Indexed {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "IndexedVideo");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_meta_method(MetaMethod::Len, |_, video, ()| Ok(video.0.len()));
        methods.add_method_mut("frame", |_, video, n| {
            video
                .0
                .frame(index(n)?)
                .map(Image::from)
                .map_err(Error::external)
        });
        methods.add_method_mut("batch", |_, video, request: Table| {
            // Count all keys so a hole cannot silently truncate the request.
            let count = request.pairs::<Value, Value>().count();
            let indices = (1..=count)
                .map(|i| index(request.raw_get(i)?))
                .collect::<Result<Vec<_>>>()?;
            video.0.batch(indices).map(images).map_err(Error::external)
        });
        methods.add_method("timestamp", |_, video, n| {
            let i = index(n)?;
            if i >= video.0.len() {
                return Err(Error::runtime("frame index out of range"));
            }
            Ok(match video.0.timestamps() {
                Some(times) => (Some(times[i].start), Some(times[i].end)),
                None => (None, None),
            })
        });
    }
}

struct Writer(VideoWriter<Cursor<Vec<u8>>>);

impl UserData for Writer {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "VideoWriter");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method_mut(
            "write",
            |_, writer, (img, duration): (UserDataRef<Image>, Option<f64>)| {
                match duration {
                    Some(seconds) => writer.0.write_for(&img.0, seconds),
                    None => writer.0.write(&img.0),
                }
                .map_err(Error::external)
            },
        );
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
            video::decode(input).map(images).map_err(Error::external)
        })?,
    )?;
    module.set(
        "reader",
        lua.create_function(|_, Source(input)| {
            VideoReader::new(input).map(Reader).map_err(Error::external)
        })?,
    )?;
    module.set(
        "writer",
        lua.create_function(|_, (name, fps): (String, f64)| {
            let format = match name.as_str() {
                "h264" => VideoFormat::H264,
                "h265" => VideoFormat::H265,
                "vp9" => VideoFormat::Vp9,
                "av1" => VideoFormat::Av1,
                "prores" => VideoFormat::ProRes,
                "ffv1" => VideoFormat::Ffv1,
                _ => return Err(Error::runtime("unknown video format")),
            };
            VideoWriter::new(Cursor::default(), format, fps)
                .map(Writer)
                .map_err(Error::external)
        })?,
    )?;
    Ok(module)
}

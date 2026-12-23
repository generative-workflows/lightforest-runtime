use lightforest_runtime::mlua::{
    Error, FromLua, Lua, MetaMethod, Result, Table, UserData, UserDataFields, UserDataMethods,
    UserDataRef, Value,
};

use crate::inference::tensor::Device;

fn parse(name: &str, index: Option<u8>) -> Result<Device> {
    match (name, index) {
        ("cpu", None) => Ok(Device::Cpu),
        ("cuda", index) => Device::cuda(index).map_err(Error::external),
        (name, None) if name.starts_with("cuda:") => {
            let suffix = &name["cuda:".len()..];
            let index = suffix
                .parse::<u8>()
                .ok()
                .filter(|i| i.to_string() == suffix)
                .ok_or_else(|| Error::runtime(format!("invalid CUDA device {name}")))?;
            Device::cuda(Some(index)).map_err(Error::external)
        }
        (_, Some(_)) => Err(Error::runtime("a separate device index requires 'cuda'")),
        _ => Err(Error::runtime(format!("unsupported device {name}"))),
    }
}

impl FromLua for Device {
    fn from_lua(value: Value, _: &Lua) -> Result<Self> {
        match value {
            Value::String(name) => parse(&name.to_str()?, None),
            Value::UserData(data) => Ok(*data.borrow::<Device>()?),
            _ => Err(Error::runtime("expected a Device or device string")),
        }
    }
}

impl UserData for Device {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "Device");
        fields.add_field_method_get("type", |_, d| {
            Ok(match d {
                Self::Cpu => "cpu",
                Self::Cuda(_) => "cuda",
            })
        });
        fields.add_field_method_get("index", |_, d| {
            Ok(match d {
                Self::Cpu => None,
                Self::Cuda(i) => Some(*i),
            })
        });
        fields.add_field_method_get("name", |_, d| match d {
            Self::Cpu => Ok("CPU".to_owned()),
            Self::Cuda(_) => Ok(d.cuda_properties().map_err(Error::external)?.name),
        });
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_meta_method(MetaMethod::Eq, |_, d, other: UserDataRef<Device>| {
            Ok(*d == *other)
        });
        methods.add_meta_method(MetaMethod::ToString, |_, d, ()| {
            Ok(match d {
                Self::Cpu => "cpu".to_owned(),
                Self::Cuda(i) => format!("cuda:{i}"),
            })
        });
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let native = lua.create_table()?;
    native.set(
        "new",
        lua.create_function(|_, (name, index): (String, Option<u8>)| parse(&name, index))?,
    )?;
    native.set(
        "count",
        lua.create_function(|_, kind: String| match kind.as_str() {
            "cpu" => Ok(1),
            "cuda" => Device::cuda_count().map_err(Error::external),
            _ => Err(Error::runtime(format!("unsupported device type {kind}"))),
        })?,
    )?;
    Ok(native)
}

pub fn cuda(lua: &Lua) -> Result<Table> {
    let native = lua.create_table()?;
    native.set(
        "getDeviceProperties",
        lua.create_function(|lua, device: Device| {
            let props = device.cuda_properties().map_err(Error::external)?;
            let result = lua.create_table()?;
            result.set("name", props.name)?;
            result.set("totalMemory", props.total_memory)?;
            result.set("major", props.major)?;
            result.set("minor", props.minor)?;
            result.set("multiProcessorCount", props.multi_processor_count)?;
            result.set_readonly(true);
            Ok(result)
        })?,
    )?;
    native.set(
        "synchronize",
        lua.create_function(|_, device: Device| device.synchronize().map_err(Error::external))?,
    )?;
    Ok(native)
}

use lightforest_runtime::mlua::{
    AnyUserData, Error, Function, Lua, MetaMethod, Result, Table, UserData, UserDataFields,
    UserDataMethods, UserDataRef, Value,
};

use super::execution;
use crate::inference::tensor::{
    Binary, Conv2d, DType, Device, Init, Interpolation, Join, Padding, Partition, Reduction,
    Tensor, Unary,
};

type T = UserDataRef<Tensor>;

// The Luau wrapper supplies its own operations, independent of the namespace
// chosen by the embedder. Native metamethods use these for mixed operands.
struct Operations(Table);

fn operation(lua: &Lua, name: &str) -> Result<Function> {
    let operations = lua
        .app_data_ref::<Operations>()
        .ok_or_else(|| Error::runtime("tensor operations unavailable"))?;
    operations.0.get(name)
}

fn transfer(
    lua: &Lua,
    source: AnyUserData,
    device: Device,
    target: Option<String>,
) -> Result<AnyUserData> {
    let t = source.borrow::<Tensor>()?;
    let target = target.map(dtype).transpose()?.unwrap_or(t.dtype());
    if t.device() == device && t.dtype() == target {
        // A no-op transfer also preserves deferred file-backed weights.
        return Ok(source.clone());
    }
    let value = t
        .to(&*execution(lua)?, device, target)
        .map_err(Error::external)?;
    lua.create_userdata(value)
}

impl UserData for Tensor {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "Tensor");
        fields.add_field_method_get("shape", |_, t| Ok(t.shape().to_vec()));
        fields.add_field_method_get("strides", |_, t| Ok(t.strides().to_vec()));
        fields.add_field_method_get("dtype", |_, t| Ok(t.dtype().name()));
        fields.add_field_method_get("device", |_, t| Ok(t.device()));
    }

    fn add_methods<M: UserDataMethods<Self>>(m: &mut M) {
        // Storage
        m.add_function("to", |lua, (t, device, dtype)| {
            transfer(lua, t, device, dtype)
        });
        m.add_function("cpu", |lua, t| transfer(lua, t, Device::Cpu, None));
        m.add_method("toBuffer", |lua, t, ()| {
            t.with_bytes(&*execution(lua)?, |bytes| lua.create_buffer(bytes))
                .map_err(Error::external)?
        });
        m.add_function("cuda", |lua, (t, index)| {
            transfer(lua, t, Device::cuda(index).map_err(Error::external)?, None)
        });
        m.add_method("clone", |lua, t, ()| {
            t.duplicate(&*execution(lua)?).map_err(Error::external)
        });
        m.add_method("contiguous", |lua, t, ()| {
            t.contiguous(&*execution(lua)?).map_err(Error::external)
        });

        // Indexing
        // mlua resolves registered fields and methods before this fallback.
        m.add_meta_function(
            MetaMethod::Index,
            |lua, (source, key): (AnyUserData, Value)| {
                if key.is_string() {
                    return Ok(Value::Nil);
                }
                operation(lua, "__index")?.call::<Value>((source, key))
            },
        );
        m.add_function(
            "indexSelect",
            |lua, (source, dim, indices): (AnyUserData, i64, Value)| {
                if indices.is_table() {
                    return operation(lua, "indexSelect")?.call::<Value>((source, dim, indices));
                }
                let tensor = source.borrow::<Tensor>()?;
                let indices: T = lua.unpack(indices)?;
                let result = tensor
                    .index_select(&*execution(lua)?, dim, &indices)
                    .map_err(Error::external)?;
                Ok(Value::UserData(lua.create_userdata(result)?))
            },
        );
        m.add_method("select", |lua, t, (d, i)| {
            t.select(&*execution(lua)?, d, i).map_err(Error::external)
        });
        m.add_method(
            "slice",
            |lua, t, (d, a, b, step): (i64, i64, i64, Option<i64>)| {
                t.slice(&*execution(lua)?, d, a, b, step.unwrap_or(1))
                    .map_err(Error::external)
            },
        );

        // Shape
        m.add_method("expand", |lua, t, shape: Vec<i64>| {
            t.expand(&*execution(lua)?, &shape).map_err(Error::external)
        });
        m.add_method(
            "flatten",
            |lua, t, (first, last): (Option<i64>, Option<i64>)| {
                t.flatten(&*execution(lua)?, first, last)
                    .map_err(Error::external)
            },
        );
        m.add_method("permute", |lua, t, dims: Vec<i64>| {
            t.permute(&*execution(lua)?, &dims).map_err(Error::external)
        });
        m.add_method("reshape", |lua, t, shape: Vec<i64>| {
            t.reshape(&*execution(lua)?, &shape)
                .map_err(Error::external)
        });
        m.add_method("squeeze", |lua, t, dim: Option<i64>| {
            t.squeeze(&*execution(lua)?, dim).map_err(Error::external)
        });
        m.add_method("transpose", |lua, t, (a, b)| {
            t.transpose(&*execution(lua)?, a, b)
                .map_err(Error::external)
        });
        m.add_method("unsqueeze", |lua, t, dim: i64| {
            t.unsqueeze(&*execution(lua)?, dim).map_err(Error::external)
        });

        // Pointwise
        for (method, name, op) in [
            (MetaMethod::Add, "add", Binary::Add),
            (MetaMethod::Div, "div", Binary::Div),
            (MetaMethod::Mul, "mul", Binary::Mul),
            (MetaMethod::Sub, "sub", Binary::Sub),
        ] {
            m.add_meta_function(method, move |lua, (a, b): (Value, Value)| {
                // Luau may pick the native metamethod for either operand.
                if a.is_table() || b.is_table() {
                    return operation(lua, name)?.call::<Value>((a, b));
                }
                let a: T = lua.unpack(a)?;
                let b: T = lua.unpack(b)?;
                let result = a
                    .binary(&*execution(lua)?, op, &b)
                    .map_err(Error::external)?;
                Ok(Value::UserData(lua.create_userdata(result)?))
            });
        }

        // Composition
        for (name, op) in [("chunk", Partition::Chunk), ("split", Partition::Split)] {
            m.add_method(name, move |lua, t, (n, dim): (i64, Option<i64>)| {
                t.partition(&*execution(lua)?, op, n, dim.unwrap_or(1))
                    .map_err(Error::external)
            });
        }
    }
}

fn dtype(name: String) -> Result<DType> {
    DType::parse(&name).map_err(Error::external)
}

pub fn module(lua: &Lua) -> Result<Table> {
    let native = lua.create_table()?;

    native.set(
        "registerOperations",
        lua.create_function(|lua, operations: Table| {
            lua.set_app_data(Operations(operations));
            Ok(())
        })?,
    )?;
    construction(lua, &native)?;
    #[cfg(feature = "media")]
    super::media::register(lua, &native)?;
    storage(lua, &native)?;
    pointwise(lua, &native)?;
    reductions(lua, &native)?;
    composition(lua, &native)?;
    activations(lua, &native)?;
    layers(lua, &native)?;

    Ok(native)
}

fn construction(lua: &Lua, native: &Table) -> Result<()> {
    native.set(
        "arange",
        lua.create_function(
            |_, (start, end, step, d, dev): (f64, f64, f64, String, Device)| {
                Tensor::arange(start, end, step, dtype(d)?, dev).map_err(Error::external)
            },
        )?,
    )?;
    for (name, init) in [
        ("empty", Init::Empty),
        ("ones", Init::Ones),
        ("rand", Init::Rand),
        ("randn", Init::Randn),
        ("zeros", Init::Zeros),
    ] {
        native.set(
            name,
            lua.create_function(move |_, (shape, d, dev): (Vec<i64>, String, Device)| {
                Tensor::create(init, &shape, dtype(d)?, dev).map_err(Error::external)
            })?,
        )?;
    }
    native.set(
        "fromTable",
        lua.create_function(|_, (values, d, dev): (Vec<f64>, String, Device)| {
            Tensor::from_values(&values, dtype(d)?, dev).map_err(Error::external)
        })?,
    )?;
    register_unary(
        lua,
        native,
        &[
            ("onesLike", Unary::OnesLike),
            ("zerosLike", Unary::ZerosLike),
        ],
    )?;
    Ok(())
}

fn storage(lua: &Lua, native: &Table) -> Result<()> {
    native.set(
        "bind",
        lua.create_function(|lua, (source, d): (AnyUserData, String)| {
            let target = dtype(d)?;
            let tensor = source.borrow::<Tensor>()?;
            if tensor.dtype() == target {
                // Preserve the exact handle, including any deferred residency.
                return Ok(source.clone());
            }
            lua.create_userdata(tensor.rebind(target).map_err(Error::external)?)
        })?,
    )?;
    native.set(
        "cast",
        lua.create_function(|lua, (t, d): (T, String)| {
            t.cast(&*execution(lua)?, dtype(d)?)
                .map_err(Error::external)
        })?,
    )?;
    native.set(
        "prefetch",
        lua.create_function(|lua, handles: Vec<T>| {
            let ctx = execution(lua)?;
            for handle in handles {
                ctx.prefetch(&handle);
            }
            Ok(())
        })?,
    )?;
    Ok(())
}

fn pointwise(lua: &Lua, native: &Table) -> Result<()> {
    register_unary(
        lua,
        native,
        &[
            ("abs", Unary::Abs),
            ("cos", Unary::Cos),
            ("exp", Unary::Exp),
            ("log", Unary::Log),
            ("neg", Unary::Neg),
            ("rsqrt", Unary::Rsqrt),
            ("sin", Unary::Sin),
            ("sqrt", Unary::Sqrt),
            ("square", Unary::Square),
        ],
    )?;
    native.set(
        "clamp",
        lua.create_function(|lua, (x, low, high): (T, f64, f64)| {
            x.clamp(&*execution(lua)?, low, high)
                .map_err(Error::external)
        })?,
    )?;
    native.set(
        "pow",
        lua.create_function(|lua, (x, exponent): (T, f64)| {
            x.pow(&*execution(lua)?, exponent).map_err(Error::external)
        })?,
    )?;
    Ok(())
}

fn reductions(lua: &Lua, native: &Table) -> Result<()> {
    for (name, op) in [
        ("amax", Reduction::Amax),
        ("amin", Reduction::Amin),
        ("mean", Reduction::Mean),
        ("sum", Reduction::Sum),
    ] {
        native.set(
            name,
            lua.create_function(move |lua, (x, dim, keep): (T, Option<i64>, Option<bool>)| {
                x.reduce(&*execution(lua)?, op, dim, keep.unwrap_or(false))
                    .map_err(Error::external)
            })?,
        )?;
    }
    Ok(())
}

fn composition(lua: &Lua, native: &Table) -> Result<()> {
    for (name, op) in [("cat", Join::Cat), ("stack", Join::Stack)] {
        native.set(
            name,
            lua.create_function(move |lua, (inputs, dim): (Vec<T>, Option<i64>)| {
                let tensors: Vec<_> = inputs.iter().map(|t| &**t).collect();
                Tensor::join(&*execution(lua)?, op, &tensors, dim.unwrap_or(1))
                    .map_err(Error::external)
            })?,
        )?;
    }
    Ok(())
}

fn activations(lua: &Lua, native: &Table) -> Result<()> {
    register_unary(
        lua,
        native,
        &[
            ("gelu", Unary::Gelu),
            ("relu", Unary::Relu),
            ("sigmoid", Unary::Sigmoid),
            ("silu", Unary::Silu),
            ("tanh", Unary::Tanh),
        ],
    )?;
    native.set(
        "softmax",
        lua.create_function(|lua, (x, dim): (T, i64)| {
            x.softmax(&*execution(lua)?, dim).map_err(Error::external)
        })?,
    )?;
    Ok(())
}

fn interpolation(mode: &str) -> Result<Interpolation> {
    match mode {
        "nearest" => Ok(Interpolation::Nearest),
        "bilinear" => Ok(Interpolation::Bilinear),
        "bicubic" => Ok(Interpolation::Bicubic),
        _ => Err(Error::runtime(format!("unknown interpolation mode {mode}"))),
    }
}

fn pair(lua: &Lua, value: Value) -> Result<[i64; 2]> {
    if value.is_table() {
        lua.unpack(value)
    } else {
        Ok([lua.unpack(value)?; 2])
    }
}

fn convolution(lua: &Lua, options: Option<Table>) -> Result<Conv2d> {
    let mut conv = Conv2d {
        stride: [1; 2],
        padding: [0; 2],
        dilation: [1; 2],
        groups: 1,
    };
    if let Some(options) = options {
        for entry in options.pairs::<String, Value>() {
            let (name, value) = entry?;
            match name.as_str() {
                "stride" => conv.stride = pair(lua, value)?,
                "padding" => conv.padding = pair(lua, value)?,
                "dilation" => conv.dilation = pair(lua, value)?,
                "groups" => conv.groups = lua.unpack(value)?,
                _ => return Err(Error::runtime(format!("unknown conv2d option {name}"))),
            }
        }
    }
    Ok(conv)
}

fn layers(lua: &Lua, native: &Table) -> Result<()> {
    native.set(
        "attention",
        lua.create_function(|lua, (q, k, v, options): (T, T, T, Option<Table>)| {
            if options.is_some_and(|o| !o.is_empty()) {
                return Err(Error::runtime("unsupported attention options"));
            }
            q.attention(&*execution(lua)?, &k, &v)
                .map_err(Error::external)
        })?,
    )?;
    native.set(
        "interpolate",
        lua.create_function(|lua, (x, size, mode, align): (T, [i64; 2], String, bool)| {
            x.interpolate(&*execution(lua)?, &size, interpolation(&mode)?, align)
                .map_err(Error::external)
        })?,
    )?;
    native.set(
        "gridSample",
        lua.create_function(
            |lua, (x, grid, mode, padding, align): (T, T, String, String, bool)| {
                let padding = match padding.as_str() {
                    "zeros" => Padding::Zeros,
                    "border" => Padding::Border,
                    "reflection" => Padding::Reflection,
                    _ => return Err(Error::runtime(format!("unknown padding mode {padding}"))),
                };
                x.grid_sample(
                    &*execution(lua)?,
                    &grid,
                    interpolation(&mode)?,
                    padding,
                    align,
                )
                .map_err(Error::external)
            },
        )?,
    )?;
    native.set(
        "conv2d",
        lua.create_function(
            |lua, (x, w, b, options): (T, T, Option<T>, Option<Table>)| {
                x.conv2d(
                    &*execution(lua)?,
                    &w,
                    b.as_deref(),
                    &convolution(lua, options)?,
                )
                .map_err(Error::external)
            },
        )?,
    )?;
    native.set(
        "batchNorm",
        lua.create_function(
            |lua, (x, mean, variance, w, b, eps): (T, T, T, T, T, Option<f64>)| {
                x.batch_norm(
                    &*execution(lua)?,
                    &mean,
                    &variance,
                    &w,
                    &b,
                    eps.unwrap_or(1e-5),
                )
                .map_err(Error::external)
            },
        )?,
    )?;
    native.set(
        "linear",
        lua.create_function(|lua, (x, w, b): (T, T, Option<T>)| {
            x.linear(&*execution(lua)?, &w, b.as_deref())
                .map_err(Error::external)
        })?,
    )?;
    native.set(
        "matmul",
        lua.create_function(|lua, (x, y): (T, T)| {
            x.binary(&*execution(lua)?, Binary::Matmul, &y)
                .map_err(Error::external)
        })?,
    )?;
    native.set(
        "rmsNorm",
        lua.create_function(|lua, (x, w, eps): (T, T, f64)| {
            x.rms_norm(&*execution(lua)?, &w, eps)
                .map_err(Error::external)
        })?,
    )?;
    Ok(())
}

fn register_unary(lua: &Lua, native: &Table, ops: &[(&str, Unary)]) -> Result<()> {
    for &(name, op) in ops {
        native.set(
            name,
            lua.create_function(move |lua, x: T| {
                x.unary(&*execution(lua)?, op).map_err(Error::external)
            })?,
        )?;
    }
    Ok(())
}

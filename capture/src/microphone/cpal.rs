use std::sync::mpsc::{SyncSender, sync_channel};
use std::time::Instant;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    Device as Native, DeviceId, FromSample, I24, SampleFormat, SizedSample, Stream,
    SupportedStreamConfig, SupportedStreamConfigRange, U24, default_host,
};

use super::stream::{native_channel, on_error};
use super::{AudioFormat, AudioInput, AudioRange, AudioStream};
use crate::device::spawn;
use crate::{DeviceInfo, Error, Result};

pub struct Device {
    pub info: DeviceInfo,
    pub formats: Vec<AudioRange>,
    pub default: AudioFormat,
    pub input: Input,
}

pub struct Input {
    id: DeviceId,
    default: SupportedStreamConfig,
    modes: Vec<SupportedStreamConfigRange>,
}

fn range(mode: &SupportedStreamConfigRange) -> AudioRange {
    AudioRange {
        channels: mode.channels(),
        min_sample_rate: mode.min_sample_rate(),
        max_sample_rate: mode.max_sample_rate(),
    }
}

fn describe(device: Native, preferred: Option<&DeviceId>) -> Result<Device> {
    let id = device.id().map_err(Error::device)?;
    let name = device.description().map_err(Error::device)?;
    let default = device.default_input_config().map_err(Error::device)?;
    let modes: Vec<_> = device
        .supported_input_configs()
        .map_err(Error::device)?
        .collect();
    let mut formats: Vec<_> = modes.iter().map(range).collect();
    // Some backends report a usable default outside their enumerated ranges.
    let format = AudioFormat {
        channels: default.channels(),
        sample_rate: default.sample_rate(),
    };
    if !formats.iter().any(|r| r.supports(format)) {
        formats.push(AudioRange {
            channels: default.channels(),
            min_sample_rate: default.sample_rate(),
            max_sample_rate: default.sample_rate(),
        });
    }
    formats.sort_by_key(|r| (r.channels, r.min_sample_rate, r.max_sample_rate));
    formats.dedup();
    Ok(Device {
        info: DeviceInfo {
            id: id.to_string(),
            name: name.name().to_owned(),
            description: name.manufacturer().map(str::to_owned),
            is_default: preferred == Some(&id),
        },
        default: format,
        input: Input { id, default, modes },
        formats,
    })
}

fn enumerate() -> Result<Vec<Device>> {
    let host = default_host();
    let preferred = host.default_input_device().and_then(|d| d.id().ok());
    let mut devices = Vec::new();
    let mut failure = None;
    for device in host.input_devices().map_err(Error::device)? {
        match describe(device, preferred.as_ref()) {
            Ok(mic) => devices.push(mic),
            Err(err) => failure = Some(err),
        }
    }
    if devices.is_empty()
        && let Some(error) = failure
    {
        return Err(error);
    }
    devices.sort_by_key(|mic| !mic.info.is_default);
    Ok(devices)
}

pub async fn discover() -> Result<Vec<Device>> {
    spawn("microphone-discovery", |tx| {
        let _ = tx.send(enumerate());
    })
    .await
}

impl Input {
    pub async fn open(&self, format: AudioFormat) -> Result<AudioStream> {
        let id = self.id.clone();
        let config = if format.sample_rate == self.default.sample_rate()
            && format.channels == self.default.channels()
        {
            self.default
        } else {
            self.modes
                .iter()
                .find(|mode| range(mode).supports(format))
                .and_then(|mode| mode.try_with_sample_rate(format.sample_rate))
                .ok_or(Error::UnsupportedFormat)?
        };
        spawn("microphone-capture", move |tx| {
            if tx.is_closed() {
                return;
            }
            let (stop, stopped) = sync_channel(1);
            let (stream, device) = match start(&id, config, format, stop) {
                Ok(started) => started,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            // Keep platform handles on their creating thread. CPAL drives the data callback.
            if tx.send(Ok(stream)).is_ok() {
                let _ = stopped.recv();
            }
            drop(device);
        })
        .await
    }
}

fn start(
    id: &DeviceId,
    config: SupportedStreamConfig,
    format: AudioFormat,
    stop: SyncSender<()>,
) -> Result<(AudioStream, Stream)> {
    let device = default_host()
        .device_by_id(id)
        .ok_or_else(|| Error::device("microphone disconnected"))?;
    let (input, stream) = native_channel(format, stop)?;
    let on_error = on_error(&stream);
    let native = match config.sample_format() {
        SampleFormat::F32 => build::<f32>,
        SampleFormat::F64 => build::<f64>,
        SampleFormat::I8 => build::<i8>,
        SampleFormat::I16 => build::<i16>,
        SampleFormat::I24 => build::<I24>,
        SampleFormat::I32 => build::<i32>,
        SampleFormat::I64 => build::<i64>,
        SampleFormat::U8 => build::<u8>,
        SampleFormat::U16 => build::<u16>,
        SampleFormat::U24 => build::<U24>,
        SampleFormat::U32 => build::<u32>,
        SampleFormat::U64 => build::<u64>,
        _ => return Err(Error::UnsupportedFormat),
    }(&device, config, input, Box::new(on_error))?;
    native.play().map_err(Error::device)?;
    Ok((stream, native))
}

fn build<T: SizedSample>(
    device: &Native,
    config: SupportedStreamConfig,
    mut input: AudioInput,
    fail: Box<dyn Fn(Error) + Send>,
) -> Result<Stream>
where
    f32: FromSample<T>,
{
    device
        .build_input_stream::<T, _, _>(
            config.config(),
            move |data, info| {
                let time = info.timestamp();
                let now = Instant::now();
                let start = now
                    .checked_sub(time.callback.duration_since(time.capture))
                    .unwrap_or(now);
                let _ = input.push(data.iter().map(|v| v.to_sample::<f32>()), start);
            },
            move |error| fail(Error::device(error)),
            None,
        )
        .map_err(Error::device)
}

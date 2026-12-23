use std::sync::mpsc;
use std::time::Instant;

use lightforest_media::{ColorInfo, Image, ImageBuffer};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{ApiBackend, CameraFormat, CameraIndex, RequestedFormat, RequestedFormatType};
use nokhwa::{Camera as Native, FormatDecoder, nokhwa_initialize, query};

use super::{VideoFormat, VideoInput, VideoStream};
use crate::device::spawn;
use crate::{DeviceInfo, Error, Result};

pub struct Device {
    pub info: DeviceInfo,
    pub formats: Vec<VideoFormat>,
    pub default: VideoFormat,
    pub input: Input,
}

pub struct Input {
    index: CameraIndex,
    modes: Vec<CameraFormat>,
}

fn format(mode: CameraFormat) -> VideoFormat {
    VideoFormat {
        width: mode.width(),
        height: mode.height(),
        fps: mode.frame_rate(),
    }
}

fn enumerate() -> Result<Vec<Device>> {
    let (sender, receiver) = mpsc::channel();
    nokhwa_initialize(move |allowed| {
        let _ = sender.send(allowed);
    });
    if !receiver.recv().map_err(Error::device)? {
        return Err(Error::device("camera permission denied"));
    }
    let mut devices = Vec::new();
    let mut failure = None;
    for info in query(ApiBackend::Auto).map_err(Error::device)? {
        let index = info.index().clone();
        let request = RequestedFormat::new::<RgbFormat>(RequestedFormatType::None);
        // Some drivers also enumerate metadata-only nodes with no image formats.
        let mut camera = match Native::new(index.clone(), request) {
            Ok(camera) => camera,
            Err(error) => {
                failure = Some(error);
                continue;
            }
        };
        let default = camera.camera_format();
        let mut modes = vec![default];
        if let Ok(available) = camera.compatible_camera_formats() {
            modes.extend(
                available
                    .into_iter()
                    .filter(|m| RgbFormat::FORMATS.contains(&m.format())),
            );
        }
        let mut formats = modes.iter().copied().map(format).collect::<Vec<_>>();
        formats.sort_by_key(|f| (f.width, f.height, f.fps));
        formats.dedup();
        devices.push(Device {
            info: DeviceInfo {
                id: index.to_string(),
                name: info.human_name(),
                description: (!info.description().is_empty())
                    .then(|| info.description().to_owned()),
                // Nokhwa exposes no preferred device. Use the first usable input.
                is_default: devices.is_empty(),
            },
            input: Input { index, modes },
            formats,
            default: format(default),
        });
    }
    if devices.is_empty()
        && let Some(error) = failure
    {
        return Err(Error::device(error));
    }
    Ok(devices)
}

pub async fn discover() -> Result<Vec<Device>> {
    spawn("camera-discovery", |tx| {
        let _ = tx.send(enumerate());
    })
    .await
}

impl Input {
    pub async fn open(&self, selected: VideoFormat) -> Result<VideoStream> {
        let mode = self
            .modes
            .iter()
            .find(|m| format(**m) == selected)
            .copied()
            .ok_or(Error::UnsupportedFormat)?;
        let index = self.index.clone();
        spawn("camera-capture", move |tx| {
            if tx.is_closed() {
                return;
            }
            let (mut camera, mut input, stream) = match start(index, mode) {
                Ok(started) => started,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            if tx.send(Ok(stream)).is_err() {
                return;
            }
            loop {
                let frame = camera.frame().map_err(Error::device).and_then(|buffer| {
                    let timestamp = Instant::now();
                    if buffer.resolution() != mode.resolution() {
                        return Err(Error::UnsupportedFormat);
                    }
                    let count = (selected.width as usize)
                        .checked_mul(selected.height as usize)
                        .ok_or(Error::InvalidSize)?;
                    let mut pixels = vec![[0u8; 3]; count];
                    buffer
                        .decode_image_to_buffer::<RgbFormat>(bytemuck::cast_slice_mut(&mut pixels))
                        .map_err(Error::device)?;
                    let image = ImageBuffer::new(
                        selected.width,
                        selected.height,
                        pixels,
                        ColorInfo::UNKNOWN,
                    )
                    .map_err(Error::device)?;
                    input.push(Image::Rgb8(image), timestamp)
                });
                if let Err(error) = frame {
                    input.fail(error);
                    break;
                }
            }
        })
        .await
    }
}

fn start(index: CameraIndex, mode: CameraFormat) -> Result<(Native, VideoInput, VideoStream)> {
    let request = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Exact(mode));
    let mut camera = Native::new(index, request).map_err(Error::device)?;
    camera.open_stream().map_err(Error::device)?;
    if format(camera.camera_format()) != format(mode) {
        return Err(Error::UnsupportedFormat);
    }
    let (input, stream) = VideoStream::channel(format(mode))?;
    Ok((camera, input, stream))
}

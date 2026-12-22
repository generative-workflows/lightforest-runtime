use std::slice::{ChunksExact, ChunksExactMut};

use super::ColorInfo;
use crate::{Result, error};

/// A nonempty rectangle with one element per pixel and no row padding.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageBuffer<P> {
    width: u32,
    height: u32,
    pixels: Vec<P>,
    color: ColorInfo,
}

impl<P> ImageBuffer<P> {
    pub fn new(width: u32, height: u32, pixels: Vec<P>, color: ColorInfo) -> Result<Self> {
        if width == 0 || height == 0 || u64::from(width) * u64::from(height) != pixels.len() as u64
        {
            return Err(error::invalid_input(
                "image size does not match pixel count",
            ));
        }
        Ok(Self {
            width,
            height,
            pixels,
            color,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn color(&self) -> ColorInfo {
        self.color
    }

    pub fn pixels(&self) -> &[P] {
        &self.pixels
    }

    pub fn pixels_mut(&mut self) -> &mut [P] {
        &mut self.pixels
    }

    pub fn into_pixels(self) -> Vec<P> {
        self.pixels
    }

    pub fn rows(&self) -> ChunksExact<'_, P> {
        self.pixels.chunks_exact(self.width as usize)
    }

    pub fn rows_mut(&mut self) -> ChunksExactMut<'_, P> {
        self.pixels.chunks_exact_mut(self.width as usize)
    }
}

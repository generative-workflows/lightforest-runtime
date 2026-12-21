use std::ptr::{self, NonNull};
use std::slice;

use ffmpeg_sys_next as sys;

use super::error::check;
use super::pixel::{self, ImageFormat};
use crate::{Error, Rect, error};

/// One owned header. Its buffers may also belong to other, read-only frames.
pub struct Frame(NonNull<sys::AVFrame>);

// SAFETY: Only reference-counted CPU frames are shared. Moving the header
// transfers exclusive ownership. Mutations require a writable frame.
unsafe impl Send for Frame {}

impl Frame {
    pub fn new() -> Result<Self, Error> {
        // SAFETY: Allocates an empty independent header.
        NonNull::new(unsafe { sys::av_frame_alloc() })
            .map(Self)
            .ok_or(error::OUT_OF_MEMORY)
    }

    pub fn try_clone(&self) -> Result<Self, Error> {
        // SAFETY: The source stays live while FFmpeg takes its own references.
        NonNull::new(unsafe { sys::av_frame_clone(self.raw()) })
            .map(Self)
            .ok_or(error::OUT_OF_MEMORY)
    }

    pub fn raw(&self) -> &sys::AVFrame {
        // SAFETY: The owned header outlives this borrow.
        unsafe { self.0.as_ref() }
    }

    pub fn raw_mut(&mut self) -> &mut sys::AVFrame {
        // SAFETY: The header is unique even when its data buffers are shared.
        unsafe { self.0.as_mut() }
    }

    pub fn make_writable(&mut self) -> Result<(), Error> {
        // SAFETY: The frame is initialized and exclusively borrowed.
        check("make frame writable", unsafe {
            sys::av_frame_make_writable(self.raw_mut())
        })?;
        Ok(())
    }

    pub fn allocate(&mut self) -> Result<(), Error> {
        // SAFETY: Only called on a fresh header with its media parameters set.
        check("allocate frame storage", unsafe {
            sys::av_frame_get_buffer(self.raw_mut(), 0)
        })?;
        Ok(())
    }

    pub fn image(width: u32, height: u32, format: ImageFormat) -> Result<Self, Error> {
        let mut frame = Self::new()?;
        let raw = frame.raw_mut();
        // SAFETY: No logging context. FFmpeg checks addressable image size.
        check("validate image dimensions", unsafe {
            sys::av_image_check_size(width, height, 0, ptr::null_mut())
        })?;
        raw.width = width as i32;
        raw.height = height as i32;
        raw.format = pixel::native(format.pixels) as i32;
        (
            raw.color_primaries,
            raw.color_trc,
            raw.colorspace,
            raw.color_range,
        ) = pixel::tags(format.color);
        frame.allocate()?;
        let raw = frame.raw_mut();
        let strides = raw.linesize.map(|n| n as isize);
        // SAFETY: The fresh buffers have exactly the dimensions and format above.
        check("fill image", unsafe {
            sys::av_image_fill_black(
                raw.data.as_ptr(),
                strides.as_ptr(),
                pixel::native(format.pixels),
                raw.color_range,
                raw.width,
                raw.height,
            )
        })?;
        Ok(frame)
    }

    pub fn image_format(&self) -> Result<ImageFormat, Error> {
        let f = self.raw();
        Ok(ImageFormat {
            pixels: pixel::pixel_format(f.format)?,
            color: pixel::color(f.color_primaries, f.color_trc, f.colorspace, f.color_range),
        })
    }

    pub fn layout(&self) -> Result<Layout, Error> {
        let f = self.raw();
        let format = pixel::pixel_format(f.format)?;
        let native = pixel::native(format);
        let mut widths = [0; 4];
        let mut sizes = [0; 4];
        // SAFETY: Both arrays have the four slots required by libavutil.
        unsafe {
            check(
                "compute row lengths",
                sys::av_image_fill_linesizes(widths.as_mut_ptr(), native, f.width),
            )?;
            check(
                "compute plane sizes",
                sys::av_image_fill_plane_sizes(
                    sizes.as_mut_ptr(),
                    native,
                    f.height,
                    widths.map(|n| n as isize).as_ptr(),
                ),
            )?;
        }
        let mut layout = Layout::default();
        for (i, &width) in widths.iter().enumerate() {
            if width == 0 {
                break;
            }
            if width < 0 || f.data[i].is_null() || f.linesize[i].unsigned_abs() < width as u32 {
                return Err(error::invalid_data("invalid video plane"));
            }
            layout.planes[i] = (width as usize, sizes[i] / width as usize);
            layout.count += 1;
        }
        Ok(layout)
    }

    pub fn plane(&self, index: usize, layout: &Layout) -> Option<Plane<'_>> {
        let &(row_bytes, height) = layout.planes.get(index)?;
        (height != 0).then_some(Plane {
            frame: self,
            index,
            row_bytes,
            height,
        })
    }

    pub fn row_mut(&mut self, index: usize, y: usize) -> Option<&mut [u8]> {
        let layout = self.layout().ok()?;
        let &(size, height) = layout.planes.get(index)?;
        if y >= height {
            return None;
        }
        self.make_writable().ok()?;
        let f = self.raw_mut();
        // SAFETY: The validated active row lies in a uniquely writable buffer.
        unsafe {
            Some(slice::from_raw_parts_mut(
                f.data[index].offset(y as isize * f.linesize[index] as isize),
                size,
            ))
        }
    }

    pub fn scale(&self, width: u32, height: u32, format: ImageFormat) -> Result<Self, Error> {
        let mut output = Self::image(width, height, format)?;
        // SAFETY: Both CPU frames describe their own format, size and color.
        let status = unsafe {
            let scaler = sys::sws_alloc_context();
            if scaler.is_null() {
                return Err(error::OUT_OF_MEMORY);
            }
            let status = sys::sws_scale_frame(scaler, output.raw_mut(), self.raw());
            sys::sws_freeContext(scaler);
            status
        };
        check("scale image", status)?;
        Ok(output)
    }

    pub fn crop(&self, rect: Rect) -> Result<Self, Error> {
        let format = self.image_format()?;
        let (sx, sy) = format.pixels.chroma_subsampling();
        if !rect.x.is_multiple_of(sx) || !rect.y.is_multiple_of(sy) {
            return Err(error::invalid_input(
                "crop origin must align with chroma samples",
            ));
        }
        let right = (self.raw().width as u32)
            .checked_sub(rect.x)
            .and_then(|n| n.checked_sub(rect.width));
        let bottom = (self.raw().height as u32)
            .checked_sub(rect.y)
            .and_then(|n| n.checked_sub(rect.height));
        let mut view = self.try_clone()?;
        let raw = view.raw_mut();
        raw.crop_top = rect.y as usize;
        raw.crop_left = rect.x as usize;
        raw.crop_bottom = bottom.ok_or(error::invalid_input("crop outside image"))? as usize;
        raw.crop_right = right.ok_or(error::invalid_input("crop outside image"))? as usize;
        // SAFETY: Crop the private header only. Read unaligned pointers solely
        // as bytes for copying into a new aligned frame.
        check("crop image", unsafe {
            sys::av_frame_apply_cropping(raw, sys::AV_FRAME_CROP_UNALIGNED as i32)
        })?;
        let mut output = Self::image(rect.width, rect.height, format)?;
        let layout = view.layout()?;
        for index in 0..layout.len() {
            let plane = view
                .plane(index, &layout)
                .expect("index is below plane count");
            for (y, row) in plane.rows().enumerate() {
                let dst = output
                    .row_mut(index, y)
                    .ok_or(error::invalid_data("invalid cropped row"))?;
                dst.copy_from_slice(row);
            }
        }
        Ok(output)
    }

    pub fn timestamp(&self) -> Option<i64> {
        let f = self.raw();
        [f.best_effort_timestamp, f.pts]
            .into_iter()
            .find(|&v| v != sys::AV_NOPTS_VALUE)
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        // SAFETY: This owner is responsible for exactly one header.
        unsafe { sys::av_frame_free(&mut self.0.as_ptr()) }
    }
}

#[derive(Default, Clone, Copy)]
pub struct Layout {
    planes: [(usize, usize); 4],
    count: usize,
}

impl Layout {
    pub fn len(&self) -> usize {
        self.count
    }
}

/// A borrowed plane. Rows exclude padding, even for negative line strides.
pub struct Plane<'a> {
    frame: &'a Frame,
    index: usize,
    row_bytes: usize,
    height: usize,
}

impl<'a> Plane<'a> {
    pub fn stride(&self) -> isize {
        self.frame.raw().linesize[self.index] as isize
    }
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }
    pub fn height(&self) -> usize {
        self.height
    }

    pub fn row(&self, y: usize) -> Option<&'a [u8]> {
        if y >= self.height {
            return None;
        }
        let data = self.frame.raw().data[self.index];
        // SAFETY: Frame construction validated the active row dimensions. The
        // decoder owns all rows, including when data points at the bottom row.
        unsafe {
            Some(slice::from_raw_parts(
                data.offset(self.stride() * y as isize),
                self.row_bytes,
            ))
        }
    }

    pub fn rows(&self) -> impl ExactSizeIterator<Item = &'a [u8]> + '_ {
        (0..self.height).map(|i| self.row(i).expect("row index is below height"))
    }

    /// A single contiguous slice is available only for tightly packed planes.
    pub fn bytes(&self) -> Option<&'a [u8]> {
        if self.stride() != self.row_bytes as isize {
            return None;
        }
        // SAFETY: All active rows are contiguous in the same retained allocation.
        unsafe {
            Some(slice::from_raw_parts(
                self.frame.raw().data[self.index],
                self.row_bytes * self.height,
            ))
        }
    }
}

//! Intel Open Image Denoise, loaded from a shared library when a picture is worth it.
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::Path;

use libloading::{Library, Symbol};

use super::Slim;
use super::develop::Rgb;

type Handle = *mut c_void;

/// `OIDN_DEVICE_TYPE_DEFAULT`: the fastest device there is.
const FASTEST: c_int = 0;
/// `OIDN_FORMAT_FLOAT3`.
const FLOAT3: c_int = 3;
/// `OIDN_FORMAT_HALF3`.
const HALF3: c_int = 259;
/// `OIDN_QUALITY_FAST` and `OIDN_QUALITY_HIGH`.
const QUICK: c_int = 4;
const BEST: c_int = 6;
/// Bytes of one of the three parts of a [`Slim`].
const HALVES: usize = size_of::<Slim>() / 3;

/// One picture inside a buffer of the library.
struct Image {
    name: &'static CStr,
    buffer: Handle,
    format: c_int,
    offset: usize,
    stride: usize,
}

/// What the library keeps from picture to picture.
struct Prepared {
    area: (usize, usize),
    noisy: Handle,
    clean: Handle,
    filters: [Handle; 3],
}

/// The neural filter: cleans the light of a picture by its colours and normals.
pub struct Denoiser {
    library: Library,
    device: Handle,
    quality: c_int,
    prepared: Option<Prepared>,
}

// SAFETY: a device of the library may be used from any thread, one call at a time, and every
// method that calls it borrows the denoiser for the whole picture.
unsafe impl Send for Denoiser {}

impl Denoiser {
    /// `path` is `libOpenImageDenoise.so` of version 2; `quick` trades care for speed.
    pub fn open(path: &Path, quick: bool) -> Result<Self, String> {
        // SAFETY: the library is the one the user names, and loading it runs only its own setup.
        let library = unsafe { Library::new(path) }.map_err(|e| format!("denoiser: {e}"))?;
        let mut denoiser = Self {
            library,
            device: std::ptr::null_mut(),
            quality: if quick { QUICK } else { BEST },
            prepared: None,
        };
        // SAFETY: the signatures are those of `oidn.h` version 2.
        unsafe {
            let new: Symbol<unsafe extern "C" fn(c_int) -> Handle> =
                denoiser.function(c"oidnNewDevice")?;
            let device = new(FASTEST);
            denoiser.device = device;
            denoiser.on(c"oidnCommitDevice", device)?;
        }
        denoiser.check()?;
        Ok(denoiser)
    }

    fn function<T>(&self, name: &CStr) -> Result<Symbol<'_, T>, String> {
        // SAFETY: every caller names the type from `oidn.h`.
        unsafe { self.library.get(name.to_bytes_with_nul()) }.map_err(|e| format!("denoiser: {e}"))
    }

    /// Calls a function that takes one handle and returns nothing.
    fn on(&self, name: &CStr, handle: Handle) -> Result<(), String> {
        let call: Symbol<unsafe extern "C" fn(Handle)> = self.function(name)?;
        // SAFETY: the handle comes from the same library and is still alive.
        unsafe { call(handle) };
        Ok(())
    }

    fn check(&self) -> Result<(), String> {
        let last: Symbol<unsafe extern "C" fn(Handle, *mut *const c_char) -> c_int> =
            self.function(c"oidnGetDeviceError")?;
        let mut message = std::ptr::null();
        // SAFETY: the message belongs to the device and is read before the next call.
        unsafe {
            if last(self.device, &mut message) == 0 {
                return Ok(());
            }
            let text = if message.is_null() {
                "no device".into()
            } else {
                CStr::from_ptr(message).to_string_lossy()
            };
            Err(format!("denoiser: {text}"))
        }
    }

    /// The light of the picture without noise.
    pub fn clean(&mut self, pixels: &[Slim], width: usize) -> Result<Vec<Rgb>, String> {
        let area = (width, pixels.len() / width);
        if self.prepared.as_ref().is_none_or(|p| p.area != area) {
            self.release();
            self.prepared = Some(self.prepare(area)?);
        }
        let prepared = self.prepared.as_ref().ok_or("no filter")?;
        let mut light: Vec<Rgb> = Vec::with_capacity(pixels.len());
        // SAFETY: the signatures are those of `oidn.h` version 2; the first buffer holds a `Slim`
        // and the last one an `Rgb` for every pixel, and reading fills all of `light`.
        unsafe {
            let write: Symbol<unsafe extern "C" fn(Handle, usize, usize, *const c_void)> =
                self.function(c"oidnWriteBuffer")?;
            let read: Symbol<unsafe extern "C" fn(Handle, usize, usize, *mut c_void)> =
                self.function(c"oidnReadBuffer")?;
            let size = size_of_val(pixels);
            write(prepared.noisy, 0, size, pixels.as_ptr().cast());
            for filter in prepared.filters {
                self.on(c"oidnExecuteFilter", filter)?;
            }
            let size = pixels.len() * size_of::<Rgb>();
            read(prepared.clean, 0, size, light.as_mut_ptr().cast());
            self.check()?;
            light.set_len(pixels.len());
        }
        Ok(light)
    }

    /// Filters for pictures of one size: colours and normals first, then the light by them.
    fn prepare(&self, area: (usize, usize)) -> Result<Prepared, String> {
        let count = area.0 * area.1;
        let buffer = |size: usize| {
            let new: Symbol<unsafe extern "C" fn(Handle, usize) -> Handle> =
                self.function(c"oidnNewBuffer")?;
            // SAFETY: the signature is that of `oidn.h` version 2.
            Ok::<Handle, String>(unsafe { new(self.device, size) })
        };
        let noisy = buffer(count * size_of::<Slim>())?;
        let clean = buffer(count * size_of::<Rgb>())?;
        self.check()?;
        let half = |name, place| Image {
            name,
            buffer: noisy,
            format: HALF3,
            offset: place * HALVES,
            stride: size_of::<Slim>(),
        };
        let guide = |name, place| {
            let output = Image {
                name: c"output",
                ..half(name, place)
            };
            self.filter(area, &[half(name, place), output], &[])
        };
        let finished = Image {
            name: c"output",
            buffer: clean,
            format: FLOAT3,
            offset: 0,
            stride: 0,
        };
        let images = [
            half(c"color", 0),
            half(c"albedo", 1),
            half(c"normal", 2),
            finished,
        ];
        Ok(Prepared {
            area,
            noisy,
            clean,
            filters: [
                guide(c"albedo", 1)?,
                guide(c"normal", 2)?,
                self.filter(area, &images, &[c"hdr", c"cleanAux"])?,
            ],
        })
    }

    fn filter(
        &self,
        (width, height): (usize, usize),
        images: &[Image],
        switches: &[&CStr],
    ) -> Result<Handle, String> {
        type SetImage = unsafe extern "C" fn(
            Handle,
            *const c_char,
            Handle,
            c_int,
            usize,
            usize,
            usize,
            usize,
            usize,
        );
        // SAFETY: the signatures are those of `oidn.h` version 2, and the images fit the buffers.
        let filter = unsafe {
            let new: Symbol<unsafe extern "C" fn(Handle, *const c_char) -> Handle> =
                self.function(c"oidnNewFilter")?;
            let set_image: Symbol<SetImage> = self.function(c"oidnSetFilterImage")?;
            let set_bool: Symbol<unsafe extern "C" fn(Handle, *const c_char, bool)> =
                self.function(c"oidnSetFilterBool")?;
            let set_int: Symbol<unsafe extern "C" fn(Handle, *const c_char, c_int)> =
                self.function(c"oidnSetFilterInt")?;
            let filter = new(self.device, c"RT".as_ptr());
            for image in images {
                set_image(
                    filter,
                    image.name.as_ptr(),
                    image.buffer,
                    image.format,
                    width,
                    height,
                    image.offset,
                    image.stride,
                    0,
                );
            }
            for name in switches {
                set_bool(filter, name.as_ptr(), true);
            }
            set_int(filter, c"quality".as_ptr(), self.quality);
            filter
        };
        self.on(c"oidnCommitFilter", filter)?;
        self.check()?;
        Ok(filter)
    }

    fn release(&mut self) {
        if let Some(old) = self.prepared.take() {
            // A library that has made these can also let them go.
            for filter in old.filters {
                let _ = self.on(c"oidnReleaseFilter", filter);
            }
            for buffer in [old.noisy, old.clean] {
                let _ = self.on(c"oidnReleaseBuffer", buffer);
            }
        }
    }
}

impl Drop for Denoiser {
    fn drop(&mut self) {
        self.release();
        if !self.device.is_null() {
            // A library without this function has never made a device.
            let _ = self.on(c"oidnReleaseDevice", self.device);
        }
    }
}

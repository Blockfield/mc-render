//! Intel Open Image Denoise, loaded from a shared library when a picture is worth it.
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::Path;

use libloading::{Library, Symbol};
use rayon::prelude::*;

use super::Pixel;
use super::develop::Rgb;

type Handle = *mut c_void;

/// `OIDN_DEVICE_TYPE_DEFAULT`: the fastest device there is.
const FASTEST: c_int = 0;
/// `OIDN_FORMAT_FLOAT3`.
const FLOAT3: c_int = 3;

/// The neural filter: cleans the light of a picture by its colours and normals.
pub struct Denoiser {
    library: Library,
    device: Handle,
}

// SAFETY: a device of the library may be used from any thread, one call at a time, and every
// method that calls it borrows the denoiser for the whole picture.
unsafe impl Send for Denoiser {}

impl Denoiser {
    /// `path` is `libOpenImageDenoise.so` of version 2.
    pub fn open(path: &Path) -> Result<Self, String> {
        // SAFETY: the library is the one the user names, and loading it runs only its own setup.
        let library = unsafe { Library::new(path) }.map_err(|e| format!("denoiser: {e}"))?;
        let mut denoiser = Self {
            library,
            device: std::ptr::null_mut(),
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
    pub fn clean(&self, pixels: &[Pixel], width: usize) -> Result<Vec<Rgb>, String> {
        let mean = |pick: fn(&Pixel) -> [f32; 4]| -> Vec<Rgb> {
            pixels
                .par_iter()
                .map(|p| {
                    let [x, y, z, _] = pick(p).map(|v| v / p.exact[3]);
                    [x, y, z]
                })
                .collect()
        };
        let mut light = mean(|p| p.exact);
        let size = std::mem::size_of_val(light.as_slice());
        let layers = [light.clone(), mean(|p| p.albedo), mean(|p| p.normal)];
        // SAFETY: the signatures are those of `oidn.h` version 2; every buffer holds `size` bytes,
        // as much as the slices it is copied from and to.
        unsafe {
            let new_buffer: Symbol<unsafe extern "C" fn(Handle, usize) -> Handle> =
                self.function(c"oidnNewBuffer")?;
            let write: Symbol<unsafe extern "C" fn(Handle, usize, usize, *const c_void)> =
                self.function(c"oidnWriteBuffer")?;
            let read: Symbol<unsafe extern "C" fn(Handle, usize, usize, *mut c_void)> =
                self.function(c"oidnReadBuffer")?;
            let buffers = layers.map(|layer| {
                let buffer = new_buffer(self.device, size);
                if !buffer.is_null() {
                    write(buffer, 0, size, layer.as_ptr().cast());
                }
                buffer
            });
            self.check()?;
            let [color, albedo, normal] = buffers;
            let area = (width, pixels.len() / width);
            self.filter(area, &[(c"albedo", albedo)], albedo, &[])?;
            self.filter(area, &[(c"normal", normal)], normal, &[])?;
            let inputs = [(c"color", color), (c"albedo", albedo), (c"normal", normal)];
            self.filter(area, &inputs, color, &[c"hdr", c"cleanAux"])?;
            read(color, 0, size, light.as_mut_ptr().cast());
            for buffer in buffers {
                self.on(c"oidnReleaseBuffer", buffer)?;
            }
        }
        self.check()?;
        Ok(light)
    }

    /// Runs one filter whose result replaces `output`.
    fn filter(
        &self,
        (width, height): (usize, usize),
        inputs: &[(&CStr, Handle)],
        output: Handle,
        switches: &[&CStr],
    ) -> Result<(), String> {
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
        unsafe {
            let new: Symbol<unsafe extern "C" fn(Handle, *const c_char) -> Handle> =
                self.function(c"oidnNewFilter")?;
            let set_image: Symbol<SetImage> = self.function(c"oidnSetFilterImage")?;
            let set_bool: Symbol<unsafe extern "C" fn(Handle, *const c_char, bool)> =
                self.function(c"oidnSetFilterBool")?;
            let filter = new(self.device, c"RT".as_ptr());
            for &(name, buffer) in inputs.iter().chain([&(c"output", output)]) {
                set_image(
                    filter,
                    name.as_ptr(),
                    buffer,
                    FLOAT3,
                    width,
                    height,
                    0,
                    0,
                    0,
                );
            }
            for name in switches {
                set_bool(filter, name.as_ptr(), true);
            }
            self.on(c"oidnCommitFilter", filter)?;
            self.on(c"oidnExecuteFilter", filter)?;
            self.on(c"oidnReleaseFilter", filter)?;
        }
        self.check()
    }
}

impl Drop for Denoiser {
    fn drop(&mut self) {
        if !self.device.is_null() {
            // A library without this function has never made a device.
            let _ = self.on(c"oidnReleaseDevice", self.device);
        }
    }
}

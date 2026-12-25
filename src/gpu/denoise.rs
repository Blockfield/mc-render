//! Intel Open Image Denoise, loaded from a shared library when a picture is worth it.
use std::ffi::{CStr, c_char, c_int, c_void};
use std::os::fd::{IntoRawFd, OwnedFd};
use std::path::Path;

use libloading::{Library, Symbol};

use super::develop::Rgb;
use super::{Gpu, Slim};

type Handle = *mut c_void;

/// What the filter runs on; the numbers are those of `OIDNDeviceType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Device {
    Fastest = 0,
    Processor = 1,
    Cuda = 3,
}

/// How the filter uses colours and normals, which are noisy where things move or blur.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guides {
    /// Two more filters clean them first.
    Cleaned,
    /// As they are: about three times faster and a little softer.
    Noisy,
    /// As they are, but steadied by rays of their own, see [`super::Quality::looks`]: closer to the truth
    /// than cleaned ones, and faster.
    Traced,
}

/// `OIDN_STORAGE_DEVICE` and `OIDN_STORAGE_HOST`.
const ON_DEVICE: c_int = 2;
const ON_HOST: c_int = 1;
/// `OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD`.
const OPAQUE_FILE: c_int = 1;
/// `OIDN_FORMAT_FLOAT3`.
const FLOAT3: c_int = 3;
/// `OIDN_FORMAT_HALF3`.
const HALF3: c_int = 259;

/// How much care the filter takes; the numbers are those of `OIDNQuality`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Care {
    Fast = 4,
    Balanced = 5,
    High = 6,
}

/// Colours that the library can write.
pub trait Written: Copy {
    #[doc(hidden)]
    const FORMAT: c_int;
}

impl Written for Rgb {
    const FORMAT: c_int = FLOAT3;
}

impl Written for [u16; 3] {
    const FORMAT: c_int = HALF3;
}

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

/// Two buffers of the card, one for the [`Slim`] pixels of a picture and one for its clean light as
/// halves, three to a pixel; the library works right in them.
pub(crate) struct Place {
    pub noisy: wgpu::Buffer,
    pub clean: wgpu::Buffer,
    number: usize,
}

/// What the library keeps from picture to picture.
struct Prepared {
    area: (usize, usize),
    format: c_int,
    noisy: Handle,
    clean: Handle,
    filters: Vec<Handle>,
}

/// The neural filter: cleans the light of a picture by its colours and normals.
pub struct Denoiser {
    library: Library,
    device: Handle,
    storage: c_int,
    care: Care,
    guides: Guides,
    prepared: Option<Prepared>,
    places: Vec<Prepared>,
}

// SAFETY: a device of the library may be used from any thread, one call at a time, and every
// method that calls it borrows the denoiser for the whole picture.
unsafe impl Send for Denoiser {}

impl Denoiser {
    /// `path` is `libOpenImageDenoise.so` of version 2.
    pub fn open(path: &Path, on: Device, guides: Guides, care: Care) -> Result<Self, String> {
        // SAFETY: the library is the one the user names, and loading it runs only its own setup.
        let library = unsafe { Library::new(path) }.map_err(|e| format!("denoiser: {e}"))?;
        let mut denoiser = Self {
            library,
            device: std::ptr::null_mut(),
            storage: ON_HOST,
            care,
            guides,
            prepared: None,
            places: Vec::new(),
        };
        // SAFETY: the signatures are those of `oidn.h` version 2.
        unsafe {
            let new: Symbol<unsafe extern "C" fn(c_int) -> Handle> =
                denoiser.function(c"oidnNewDevice")?;
            let device = new(on as c_int);
            denoiser.device = device;
            denoiser.on(c"oidnCommitDevice", device)?;
        }
        denoiser.check()?;
        if denoiser.kind()? != Device::Processor as c_int {
            denoiser.storage = ON_DEVICE;
        }
        Ok(denoiser)
    }

    /// The `OIDNDeviceType` that the library has settled on.
    fn kind(&self) -> Result<c_int, String> {
        self.ask(c"type")
    }

    /// Whether the library can work in memory that Vulkan has given away.
    pub(crate) fn shares(&self) -> bool {
        let cuda = self.kind() == Ok(Device::Cuda as c_int);
        cuda && self
            .ask(c"externalMemoryTypes")
            .is_ok_and(|kinds| kinds & OPAQUE_FILE != 0)
    }

    fn ask(&self, about: &CStr) -> Result<c_int, String> {
        // SAFETY: the signature is that of `oidn.h` version 2, and the name is one it lists.
        unsafe {
            let ask: Symbol<unsafe extern "C" fn(Handle, *const c_char) -> c_int> =
                self.function(c"oidnGetDeviceInt")?;
            Ok(ask(self.device, about.as_ptr()))
        }
    }

    /// What the filter runs on, for people to read.
    pub fn runs_on(&self) -> &'static str {
        match self.kind() {
            Ok(1) => "the processor",
            Ok(3) => "CUDA",
            Ok(4) => "HIP",
            _ => "another device",
        }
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

    /// The light of the picture without noise; `pixels` are the bytes of a [`Slim`] for each.
    pub fn clean<T: Written>(&mut self, pixels: &[u8], width: usize) -> Result<Vec<T>, String> {
        let count = pixels.len() / size_of::<Slim>();
        let area = (width, count / width);
        let fits = |p: &Prepared| p.area == area && p.format == T::FORMAT;
        if !self.prepared.as_ref().is_some_and(fits) {
            if let Some(old) = self.prepared.take() {
                self.let_go(old);
            }
            self.prepared = Some(self.prepare(area, T::FORMAT, size_of::<T>())?);
        }
        let prepared = self.prepared.as_ref().ok_or("no filter")?;
        let mut light: Vec<T> = Vec::with_capacity(count);
        // SAFETY: the signatures are those of `oidn.h` version 2; the first buffer holds a `Slim`
        // and the last one a `T` for every pixel, both ends outlive the wait for the device, and
        // reading fills all of `light`.
        unsafe {
            let write: Symbol<unsafe extern "C" fn(Handle, usize, usize, *const c_void)> =
                self.function(c"oidnWriteBufferAsync")?;
            let read: Symbol<unsafe extern "C" fn(Handle, usize, usize, *mut c_void)> =
                self.function(c"oidnReadBufferAsync")?;
            let run: Symbol<unsafe extern "C" fn(Handle)> =
                self.function(c"oidnExecuteFilterAsync")?;
            let wait: Symbol<unsafe extern "C" fn(Handle)> = self.function(c"oidnSyncDevice")?;
            write(prepared.noisy, 0, pixels.len(), pixels.as_ptr().cast());
            for filter in &prepared.filters {
                run(*filter);
            }
            let size = count * size_of::<T>();
            read(prepared.clean, 0, size, light.as_mut_ptr().cast());
            wait(self.device);
            self.check()?;
            light.set_len(count);
        }
        Ok(light)
    }

    /// Filters for pictures of one size: colours and normals first, then the light by them.
    fn prepare(
        &self,
        area: (usize, usize),
        format: c_int,
        size: usize,
    ) -> Result<Prepared, String> {
        let count = area.0 * area.1;
        let buffer = |size: usize| {
            let new: Symbol<unsafe extern "C" fn(Handle, usize, c_int) -> Handle> =
                self.function(c"oidnNewBufferWithStorage")?;
            // SAFETY: the signature is that of `oidn.h` version 2.
            Ok::<Handle, String>(unsafe { new(self.device, size, self.storage) })
        };
        let noisy = buffer(count * size_of::<Slim>())?;
        let clean = buffer(count * size)?;
        self.check()?;
        self.furnish(area, format, noisy, clean)
    }

    /// Makes room for one more picture that stays on the card all the way.
    pub(crate) fn place(&mut self, gpu: &Gpu, area: (usize, usize)) -> Result<Place, String> {
        let count = area.0 * area.1;
        let halves = (count * size_of::<[u16; 3]>()).next_multiple_of(4);
        let noisy = gpu.share("noisy", (count * size_of::<Slim>()) as u64)?;
        let clean = gpu.share("clean", halves as u64)?;
        let opened = [
            self.open_shared(noisy.file, noisy.size)?,
            self.open_shared(clean.file, clean.size)?,
        ];
        let ready = self.furnish(area, HALF3, opened[0], opened[1])?;
        self.places.push(ready);
        Ok(Place {
            noisy: noisy.buffer,
            clean: clean.buffer,
            number: self.places.len() - 1,
        })
    }

    fn open_shared(&self, file: OwnedFd, size: usize) -> Result<Handle, String> {
        type Open = unsafe extern "C" fn(Handle, c_int, c_int, usize) -> Handle;
        let open: Symbol<Open> = self.function(c"oidnNewSharedBufferFromFD")?;
        // SAFETY: the signature is that of `oidn.h` version 2, and the file, which the library
        // takes over, stands for `size` bytes of the card.
        let buffer = unsafe { open(self.device, OPAQUE_FILE, file.into_raw_fd(), size) };
        self.check()?;
        Ok(buffer)
    }

    /// Cleans what lies in a place; the card must be done with writing there.
    pub(crate) fn clean_in(&self, place: &Place) -> Result<(), String> {
        let run: Symbol<unsafe extern "C" fn(Handle)> = self.function(c"oidnExecuteFilterAsync")?;
        for filter in &self.places[place.number].filters {
            // SAFETY: the signature is that of `oidn.h` version 2, and the filter is alive.
            unsafe { run(*filter) };
        }
        self.on(c"oidnSyncDevice", self.device)?;
        self.check()
    }

    /// The filters that go from one buffer of the library to another.
    fn furnish(
        &self,
        area: (usize, usize),
        format: c_int,
        noisy: Handle,
        clean: Handle,
    ) -> Result<Prepared, String> {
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
            format,
            offset: 0,
            stride: 0,
        };
        let images = [
            half(c"color", 0),
            half(c"albedo", 1),
            half(c"normal", 2),
            finished,
        ];
        let mut filters = Vec::new();
        let mut switches = vec![c"hdr"];
        if self.guides == Guides::Cleaned {
            filters.extend([guide(c"albedo", 1)?, guide(c"normal", 2)?]);
            switches.push(c"cleanAux");
        }
        filters.push(self.filter(area, &images, &switches)?);
        Ok(Prepared {
            area,
            format,
            noisy,
            clean,
            filters,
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
            set_int(filter, c"quality".as_ptr(), self.care as c_int);
            filter
        };
        self.on(c"oidnCommitFilter", filter)?;
        self.check()?;
        Ok(filter)
    }

    fn let_go(&self, old: Prepared) {
        // A library that has made these can also let them go.
        for filter in old.filters {
            let _ = self.on(c"oidnReleaseFilter", filter);
        }
        for buffer in [old.noisy, old.clean] {
            let _ = self.on(c"oidnReleaseBuffer", buffer);
        }
    }
}

impl Drop for Denoiser {
    fn drop(&mut self) {
        for old in std::mem::take(&mut self.places)
            .into_iter()
            .chain(self.prepared.take())
        {
            self.let_go(old);
        }
        if !self.device.is_null() {
            // A library without this function has never made a device.
            let _ = self.on(c"oidnReleaseDevice", self.device);
        }
    }
}

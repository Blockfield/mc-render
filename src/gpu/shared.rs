//! Memory of the card that Vulkan and another library on the same card both see.
use std::os::fd::{FromRawFd, OwnedFd};

use ash::{khr, vk};
use wgpu::hal::{self, api::Vulkan};

use super::Gpu;

/// A buffer on the card and the file by which others open its memory.
pub(crate) struct Shared {
    pub buffer: wgpu::Buffer,
    pub file: OwnedFd,
    /// Bytes behind the file, no fewer than the buffer has.
    pub size: usize,
}

const OPAQUE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;

impl Gpu {
    /// A buffer for shaders and copies whose memory can be given away.
    pub(crate) fn share(&self, label: &str, size: u64) -> Result<Shared, String> {
        let wrong = |e: vk::Result| format!("share memory of the card: {e}");
        // SAFETY: the raw device is used while its guard is alive and never destroyed here; the
        // buffer gets memory of the kind and size it asks for before anything touches it, and
        // wgpu, told of the same size and uses, owns both from then on. The file is new and ours.
        unsafe {
            let device = self
                .device
                .as_hal::<Vulkan>()
                .ok_or("the card is not open through Vulkan")?;
            if !device
                .enabled_device_extensions()
                .contains(&khr::external_memory_fd::NAME)
            {
                return Err("the driver does not share memory".to_owned());
            }
            let raw = device.raw_device();
            let instance = device.shared_instance().raw_instance();
            let mut outside = vk::ExternalMemoryBufferCreateInfo::default().handle_types(OPAQUE);
            let uses = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let wanted = vk::BufferCreateInfo::default()
                .size(size)
                .usage(uses)
                .push_next(&mut outside);
            let buffer = raw.create_buffer(&wanted, None).map_err(wrong)?;
            let needs = raw.get_buffer_memory_requirements(buffer);
            let kinds =
                instance.get_physical_device_memory_properties(device.raw_physical_device());
            let kind = kinds
                .memory_types_as_slice()
                .iter()
                .enumerate()
                .position(|(at, kind)| {
                    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
                    needs.memory_type_bits & (1 << at) != 0 && kind.property_flags.contains(local)
                });
            let given = kind
                .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)
                .and_then(|kind| {
                    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(OPAQUE);
                    let room = vk::MemoryAllocateInfo::default()
                        .allocation_size(needs.size)
                        .memory_type_index(kind as u32)
                        .push_next(&mut export);
                    raw.allocate_memory(&room, None)
                });
            let memory = match given {
                Ok(memory) => memory,
                Err(e) => {
                    raw.destroy_buffer(buffer, None);
                    return Err(wrong(e));
                }
            };
            let ask = vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(OPAQUE);
            let files = khr::external_memory_fd::Device::new(instance, raw);
            let file = raw
                .bind_buffer_memory(buffer, memory, 0)
                .and_then(|()| files.get_memory_fd(&ask));
            let file = match file {
                Ok(file) => OwnedFd::from_raw_fd(file),
                Err(e) => {
                    raw.destroy_buffer(buffer, None);
                    raw.free_memory(memory, None);
                    return Err(wrong(e));
                }
            };
            let owned = hal::vulkan::Buffer::from_raw_managed(buffer, memory, 0, needs.size);
            let buffer = self.device.create_buffer_from_hal::<Vulkan>(
                owned,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            );
            Ok(Shared {
                buffer,
                file,
                size: needs.size as usize,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_buffer_keeps_what_the_card_writes() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        let Ok(shared) = gpu.share("test", 1024) else {
            return;
        };
        let bytes: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        gpu.queue.write_buffer(&shared.buffer, 0, &bytes);
        let back: Vec<u8> = gpu.receive(gpu.send(&shared.buffer)).unwrap();
        assert!(back == bytes && shared.size >= bytes.len());
    }
}

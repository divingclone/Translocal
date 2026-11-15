// Package gpu reads NVIDIA GPU information through NVML, which ships with
// the display driver, so no CUDA toolkit is required.
package gpu

import (
	"errors"
	"fmt"
)

// Device describes one NVIDIA GPU at the time of the query.
type Device struct {
	Index      int
	UUID       string // e.g. "GPU-…", stable across reboots; used for CUDA_VISIBLE_DEVICES
	Name       string
	SM         int // compute capability times ten, e.g. 120 for RTX 50
	TotalBytes uint64
	FreeBytes  uint64
}

// UsedBytes is the memory in use by all processes, including the desktop.
func (d Device) UsedBytes() uint64 { return d.TotalBytes - d.FreeBytes }

// System is a snapshot of the driver and its GPUs.
type System struct {
	Driver    string // display driver version, e.g. "610.88"
	CUDAMajor int    // highest CUDA version the driver supports
	CUDAMinor int
	Devices   []Device
}

// MinCUDA is the CUDA version the bundled PyTorch/vLLM runtime is built for.
const MinCUDA = 13

// ErrNoDriver means NVML could not be loaded: no NVIDIA GPU or driver.
var ErrNoDriver = errors.New("未检测到 NVIDIA 显卡驱动。Translocal 需要 NVIDIA 显卡（RTX 30 系列或更新）和最新驱动。")

// Best returns the device with the most free memory.
func (s System) Best() (Device, bool) {
	var best Device
	found := false
	for _, d := range s.Devices {
		if !found || d.FreeBytes > best.FreeBytes {
			best, found = d, true
		}
	}
	return best, found
}

// Find returns the device with the given UUID, or the best device if uuid is
// empty or no longer present.
func (s System) Find(uuid string) (Device, bool) {
	for _, d := range s.Devices {
		if d.UUID == uuid {
			return d, true
		}
	}
	return s.Best()
}

// CheckDriver returns a user-facing error if the driver is too old for the
// bundled runtime.
func (s System) CheckDriver() error {
	if s.CUDAMajor < MinCUDA {
		return fmt.Errorf("NVIDIA 驱动 %s 过旧（支持 CUDA %d.%d），需要支持 CUDA %d 的新驱动。请到 NVIDIA 官网或 GeForce Experience 更新驱动后重试。",
			s.Driver, s.CUDAMajor, s.CUDAMinor, MinCUDA)
	}
	return nil
}

// CheckDevice returns a user-facing error if the device cannot run the
// bundled runtime at all.
func CheckDevice(d Device) error {
	if d.SM < 80 {
		return fmt.Errorf("%s 暂不受支持：需要 RTX 30 系列或更新的显卡（计算能力 8.0 以上，当前 %d.%d）。", d.Name, d.SM/10, d.SM%10)
	}
	return nil
}

// GiB converts bytes to GiB for display.
func GiB(b uint64) float64 { return float64(b) / (1 << 30) }

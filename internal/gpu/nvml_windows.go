package gpu

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"syscall"
	"unsafe"
)

var nvml struct {
	once  sync.Once
	err   error
	procs map[string]*syscall.Proc
}

var nvmlFunctions = []string{
	"nvmlInit_v2", "nvmlSystemGetDriverVersion", "nvmlSystemGetCudaDriverVersion_v2",
	"nvmlDeviceGetCount_v2", "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetName", "nvmlDeviceGetUUID",
	"nvmlDeviceGetMemoryInfo", "nvmlDeviceGetCudaComputeCapability",
}

// loadNVML loads nvml.dll once. The driver installs it in System32; older
// drivers used the NVSMI folder.
func loadNVML() error {
	nvml.once.Do(func() {
		system := os.Getenv("SystemRoot")
		if system == "" {
			system = `C:\Windows`
		}
		candidates := []string{
			filepath.Join(system, "System32", "nvml.dll"),
			filepath.Join(os.Getenv("ProgramFiles"), "NVIDIA Corporation", "NVSMI", "nvml.dll"),
		}
		var dll *syscall.DLL
		for _, path := range candidates {
			if d, err := syscall.LoadDLL(path); err == nil {
				dll = d
				break
			}
		}
		if dll == nil {
			nvml.err = ErrNoDriver
			return
		}
		nvml.procs = map[string]*syscall.Proc{}
		for _, name := range nvmlFunctions {
			p, err := dll.FindProc(name)
			if err != nil {
				nvml.err = fmt.Errorf("NVIDIA 驱动版本过旧（缺少 %s），请更新驱动。", name)
				return
			}
			nvml.procs[name] = p
		}
		if r := call("nvmlInit_v2"); r != 0 {
			nvml.err = fmt.Errorf("NVIDIA 驱动初始化失败：%s。请重启电脑或重新安装显卡驱动。", errorString(r))
		}
	})
	return nvml.err
}

func call(name string, args ...uintptr) uintptr {
	r, _, _ := nvml.procs[name].Call(args...)
	return r
}

func errorString(code uintptr) string {
	names := map[uintptr]string{1: "未初始化", 2: "参数无效", 3: "不支持", 4: "无权限", 6: "未找到", 9: "驱动未加载",
		12: "驱动与库版本不匹配，请重启电脑", 15: "显卡已断开", 999: "未知错误"}
	if name, ok := names[code]; ok {
		return fmt.Sprintf("NVML 错误 %d（%s）", code, name)
	}
	return fmt.Sprintf("NVML 错误 %d", code)
}

func cString(p *byte, max int) string {
	buf := unsafe.Slice(p, max)
	for i, b := range buf {
		if b == 0 {
			return string(buf[:i])
		}
	}
	return string(buf)
}

func stringCall(name string, args ...uintptr) (string, error) {
	buf := make([]byte, 256)
	all := append(args, uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	if r := call(name, all...); r != 0 {
		return "", fmt.Errorf("%s: %s", name, errorString(r))
	}
	return cString(&buf[0], len(buf)), nil
}

// Query reads the driver and all GPUs. It is cheap enough to call every second.
func Query() (System, error) {
	if err := loadNVML(); err != nil {
		return System{}, err
	}
	var s System
	var err error
	if s.Driver, err = stringCall("nvmlSystemGetDriverVersion"); err != nil {
		return s, err
	}
	var cuda int32
	if r := call("nvmlSystemGetCudaDriverVersion_v2", uintptr(unsafe.Pointer(&cuda))); r != 0 {
		return s, fmt.Errorf("读取驱动 CUDA 版本失败：%s", errorString(r))
	}
	s.CUDAMajor, s.CUDAMinor = int(cuda/1000), int(cuda%1000/10)
	var count uint32
	if r := call("nvmlDeviceGetCount_v2", uintptr(unsafe.Pointer(&count))); r != 0 {
		return s, fmt.Errorf("读取显卡数量失败：%s", errorString(r))
	}
	for i := uint32(0); i < count; i++ {
		var handle uintptr
		if r := call("nvmlDeviceGetHandleByIndex_v2", uintptr(i), uintptr(unsafe.Pointer(&handle))); r != 0 {
			continue // e.g. a GPU lost to a driver reset; report the others
		}
		d := Device{Index: int(i)}
		if d.Name, err = stringCall("nvmlDeviceGetName", handle); err != nil {
			continue
		}
		if d.UUID, err = stringCall("nvmlDeviceGetUUID", handle); err != nil {
			continue
		}
		var major, minor int32
		if call("nvmlDeviceGetCudaComputeCapability", handle, uintptr(unsafe.Pointer(&major)), uintptr(unsafe.Pointer(&minor))) != 0 {
			continue
		}
		d.SM = int(major*10 + minor)
		var mem struct{ Total, Free, Used uint64 }
		if call("nvmlDeviceGetMemoryInfo", handle, uintptr(unsafe.Pointer(&mem))) != 0 {
			continue
		}
		d.TotalBytes, d.FreeBytes = mem.Total, mem.Free
		s.Devices = append(s.Devices, d)
	}
	if len(s.Devices) == 0 {
		return s, ErrNoDriver
	}
	return s, nil
}

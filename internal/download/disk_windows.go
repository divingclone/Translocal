package download

import (
	"errors"
	"syscall"
	"unsafe"
)

var procGetDiskFreeSpaceExW = syscall.NewLazyDLL("kernel32.dll").NewProc("GetDiskFreeSpaceExW")

// freeDiskBytes returns the space available to the user on dir's volume.
func freeDiskBytes(dir string) (uint64, error) {
	p, err := syscall.UTF16PtrFromString(dir)
	if err != nil {
		return 0, err
	}
	var free uint64
	if ok, _, err := procGetDiskFreeSpaceExW.Call(uintptr(unsafe.Pointer(p)), uintptr(unsafe.Pointer(&free)), 0, 0); ok == 0 {
		return 0, err
	}
	return free, nil
}

func isDiskFull(err error) bool {
	var errno syscall.Errno
	return errors.As(err, &errno) && (errno == 112 || errno == 39) // ERROR_DISK_FULL, ERROR_HANDLE_DISK_FULL
}

func diskError(err error) error {
	if isDiskFull(err) {
		return errors.New("磁盘空间不足，下载已暂停。请清理磁盘或在设置中更换模型文件夹后继续。")
	}
	return err
}

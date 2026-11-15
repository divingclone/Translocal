package engine

import (
	"fmt"
	"sync"
	"syscall"
	"unsafe"
)

// A job is a Windows Job Object holding the vLLM process tree: the API
// server, its engine core and any compiler workers. Closing the last handle
// kills every process in it, so nothing survives Translocal exiting or
// crashing and VRAM is always released.
type job struct {
	mu     sync.Mutex
	handle syscall.Handle
	closed bool
}

var (
	kernel32                     = syscall.NewLazyDLL("kernel32.dll")
	procCreateJobObjectW         = kernel32.NewProc("CreateJobObjectW")
	procSetInformationJobObject  = kernel32.NewProc("SetInformationJobObject")
	procAssignProcessToJobObject = kernel32.NewProc("AssignProcessToJobObject")
	procTerminateJobObject       = kernel32.NewProc("TerminateJobObject")
)

const (
	jobObjectExtendedLimitInformation = 9
	jobObjectLimitKillOnJobClose      = 0x2000
	processSetQuota                   = 0x0100
	processTerminate                  = 0x0001
	createNoWindow                    = 0x08000000
	createNewProcessGroup             = 0x00000200
)

type jobBasicLimit struct {
	PerProcessUserTimeLimit int64
	PerJobUserTimeLimit     int64
	LimitFlags              uint32
	MinimumWorkingSetSize   uintptr
	MaximumWorkingSetSize   uintptr
	ActiveProcessLimit      uint32
	Affinity                uintptr
	PriorityClass           uint32
	SchedulingClass         uint32
}

type jobExtendedLimit struct {
	Basic                 jobBasicLimit
	IoInfo                [6]uint64
	ProcessMemoryLimit    uintptr
	JobMemoryLimit        uintptr
	PeakProcessMemoryUsed uintptr
	PeakJobMemoryUsed     uintptr
}

func newJob() (*job, error) {
	h, _, err := procCreateJobObjectW.Call(0, 0)
	if h == 0 {
		return nil, fmt.Errorf("CreateJobObject: %w", err)
	}
	info := jobExtendedLimit{Basic: jobBasicLimit{LimitFlags: jobObjectLimitKillOnJobClose}}
	ok, _, err := procSetInformationJobObject.Call(h, jobObjectExtendedLimitInformation,
		uintptr(unsafe.Pointer(&info)), unsafe.Sizeof(info))
	if ok == 0 {
		syscall.CloseHandle(syscall.Handle(h))
		return nil, fmt.Errorf("SetInformationJobObject: %w", err)
	}
	return &job{handle: syscall.Handle(h)}, nil
}

// assign adds a process to the job. Its children join automatically.
func (j *job) assign(pid int) error {
	p, err := syscall.OpenProcess(processSetQuota|processTerminate, false, uint32(pid))
	if err != nil {
		return fmt.Errorf("OpenProcess: %w", err)
	}
	defer syscall.CloseHandle(p)
	if ok, _, err := procAssignProcessToJobObject.Call(uintptr(j.handle), uintptr(p)); ok == 0 {
		return fmt.Errorf("AssignProcessToJobObject: %w", err)
	}
	return nil
}

// terminate kills every process in the job. It is safe to call at any time,
// also after close, from any goroutine.
func (j *job) terminate() {
	j.mu.Lock()
	defer j.mu.Unlock()
	if !j.closed {
		procTerminateJobObject.Call(uintptr(j.handle), 1)
	}
}

// close releases the job; any process still in it is killed.
func (j *job) close() {
	j.mu.Lock()
	defer j.mu.Unlock()
	if !j.closed {
		syscall.CloseHandle(j.handle)
		j.closed = true
	}
}

func hiddenProcess() *syscall.SysProcAttr {
	return &syscall.SysProcAttr{HideWindow: true, CreationFlags: createNoWindow | createNewProcessGroup}
}

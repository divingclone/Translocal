package gpu

import (
	"errors"
	"testing"
)

func TestQueryRealDevice(t *testing.T) {
	s, err := Query()
	if errors.Is(err, ErrNoDriver) {
		t.Skip("no NVIDIA driver on this machine")
	}
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range s.Devices {
		t.Logf("driver %s (CUDA %d.%d): #%d %s sm%d %s total %.2f GiB free %.2f GiB",
			s.Driver, s.CUDAMajor, s.CUDAMinor, d.Index, d.Name, d.SM, d.UUID, GiB(d.TotalBytes), GiB(d.FreeBytes))
		if d.TotalBytes == 0 || d.FreeBytes > d.TotalBytes || d.SM == 0 || len(d.UUID) < 8 {
			t.Errorf("implausible device: %+v", d)
		}
	}
}

func TestSelection(t *testing.T) {
	s := System{CUDAMajor: 13, Devices: []Device{
		{Index: 0, UUID: "GPU-a", FreeBytes: 4 << 30, TotalBytes: 8 << 30, SM: 86},
		{Index: 1, UUID: "GPU-b", FreeBytes: 20 << 30, TotalBytes: 24 << 30, SM: 89},
	}}
	if d, _ := s.Best(); d.UUID != "GPU-b" {
		t.Errorf("Best picked %s", d.UUID)
	}
	if d, _ := s.Find("GPU-a"); d.UUID != "GPU-a" {
		t.Errorf("Find picked %s", d.UUID)
	}
	if d, _ := s.Find("GPU-gone"); d.UUID != "GPU-b" {
		t.Errorf("missing UUID should fall back to Best, got %s", d.UUID)
	}
	if err := (System{CUDAMajor: 12, CUDAMinor: 8, Driver: "560.0"}).CheckDriver(); err == nil {
		t.Error("CUDA 12 driver must be rejected")
	}
	if err := CheckDevice(Device{Name: "RTX 2080", SM: 75}); err == nil {
		t.Error("sm 75 must be rejected")
	}
}

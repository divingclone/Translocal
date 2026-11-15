package main

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"unsafe"
)

func TestStubDLLLoadsAndFails(t *testing.T) {
	exports := []string{"cusparseCreate", "cusparseGetErrorString", "cusolverDnCreate", "Zeta"}
	path := filepath.Join(t.TempDir(), "stubtest64_1.dll")
	if err := os.WriteFile(path, stubDLL("stubtest64_1.dll", exports), 0o644); err != nil {
		t.Fatal(err)
	}
	dll, err := syscall.LoadDLL(path)
	if err != nil {
		t.Fatalf("Windows refused the stub: %v", err)
	}
	defer dll.Release()
	for _, name := range []string{"cusparseCreate", "cusolverDnCreate", "Zeta"} {
		proc, err := dll.FindProc(name)
		if err != nil {
			t.Fatalf("%s not exported: %v", name, err)
		}
		if r, _, _ := proc.Call(0, 0); r != 1 {
			t.Errorf("%s returned %d, want the error status 1", name, r)
		}
	}
	proc, err := dll.FindProc("cusparseGetErrorString")
	if err != nil {
		t.Fatal(err)
	}
	r, _, _ := proc.Call(1)
	p := *(*unsafe.Pointer)(unsafe.Pointer(&r)) // a pointer into the loaded DLL
	msg := unsafe.String((*byte)(p), len(stubMessage)-1)
	if msg != stubMessage[:len(stubMessage)-1] {
		t.Errorf("error string = %q", msg)
	}
	if _, err := dll.FindProc("missing"); err == nil {
		t.Error("only the given names may be exported")
	}
}

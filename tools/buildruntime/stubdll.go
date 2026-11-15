package main

import (
	"bytes"
	"encoding/binary"
	"sort"
	"strings"
)

// stubMessage is what a stub's error-string functions return.
const stubMessage = "not included in the Translocal runtime\x00"

// stubDLL returns a 64-bit Windows DLL named name exporting every function
// in exports. It replaces a CUDA library that torch_cuda.dll links to but
// text translation never calls (FFT, sparse and dense solvers): Windows
// refuses to load torch_cuda.dll without the file, and the real libraries
// take hundreds of megabytes.
//
// Each function returns 1, which is "not initialized" or "invalid" in the
// status codes of these libraries, so a call fails with an error instead of
// computing anything. Functions whose name ends in "ErrorString" return
// stubMessage, so formatting that error is safe too.
func stubDLL(name string, exports []string) []byte {
	const (
		fileAlign    = 0x200
		sectionAlign = 0x1000
		headerSize   = 0x400
		sectionRVA   = 0x1000
	)
	names := append([]string(nil), exports...)
	sort.Strings(names) // the loader binary-searches export names

	// Section layout: two functions, the message, then the export data.
	var sec bytes.Buffer
	failRVA := uint32(sectionRVA)
	sec.Write([]byte{0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3}) // mov eax, 1; ret
	stringRVA := uint32(sectionRVA + sec.Len())
	// lea rax, [rip+disp32]; ret — the message follows these 8 bytes.
	sec.Write([]byte{0x48, 0x8D, 0x05})
	binary.Write(&sec, binary.LittleEndian, uint32(1)) // disp32: skip the ret
	sec.WriteByte(0xC3)
	sec.WriteString(stubMessage)
	for sec.Len()%8 != 0 {
		sec.WriteByte(0)
	}

	n := uint32(len(names))
	dirRVA := uint32(sectionRVA + sec.Len())
	funcsRVA := dirRVA + 40
	namePtrsRVA := funcsRVA + 4*n
	ordinalsRVA := namePtrsRVA + 4*n
	dllNameRVA := ordinalsRVA + 2*n
	// Export directory.
	le := func(v any) { binary.Write(&sec, binary.LittleEndian, v) }
	le(uint32(0))   // characteristics
	le(uint32(0))   // time stamp: reproducible output
	le(uint32(0))   // version
	le(dllNameRVA)  // name
	le(uint32(1))   // ordinal base
	le(n)           // number of functions
	le(n)           // number of names
	le(funcsRVA)    // address of functions
	le(namePtrsRVA) // address of names
	le(ordinalsRVA) // address of name ordinals
	for _, e := range names {
		if strings.HasSuffix(e, "ErrorString") {
			le(stringRVA)
		} else {
			le(failRVA)
		}
	}
	nameRVA := dllNameRVA + uint32(len(name)) + 1
	for _, e := range names {
		le(nameRVA)
		nameRVA += uint32(len(e)) + 1
	}
	for i := range names {
		le(uint16(i))
	}
	sec.WriteString(name + "\x00")
	for _, e := range names {
		sec.WriteString(e + "\x00")
	}
	exportSize := uint32(sectionRVA+sec.Len()) - dirRVA
	virtualSize := uint32(sec.Len())
	for sec.Len()%fileAlign != 0 {
		sec.WriteByte(0)
	}
	align := func(v, a uint32) uint32 { return (v + a - 1) / a * a }

	var out bytes.Buffer
	w := func(v any) { binary.Write(&out, binary.LittleEndian, v) }
	// DOS header: only the signature and the offset of the PE header.
	dos := make([]byte, 0x40)
	copy(dos, "MZ")
	binary.LittleEndian.PutUint32(dos[0x3C:], 0x40)
	out.Write(dos)
	out.WriteString("PE\x00\x00")
	// COFF header.
	w(uint16(0x8664))                   // AMD64
	w(uint16(1))                        // sections
	w(uint32(0))                        // time stamp
	w(uint32(0))                        // symbol table
	w(uint32(0))                        // symbols
	w(uint16(240))                      // optional header size
	w(uint16(0x2000 | 0x0020 | 0x0002)) // DLL, large address aware, executable image
	// Optional header (PE32+).
	w(uint16(0x20B))
	w(uint8(14)) // linker version
	w(uint8(0))
	w(align(virtualSize, fileAlign)) // size of code
	w(uint32(0))                     // initialized data
	w(uint32(0))                     // uninitialized data
	w(uint32(0))                     // entry point: none needed
	w(uint32(sectionRVA))            // base of code
	w(uint64(0x180000000))           // image base
	w(uint32(sectionAlign))
	w(uint32(fileAlign))
	w(uint16(6)) // OS version
	w(uint16(0))
	w(uint16(0)) // image version
	w(uint16(0))
	w(uint16(6)) // subsystem version
	w(uint16(0))
	w(uint32(0))                                             // Win32 version
	w(uint32(sectionRVA) + align(virtualSize, sectionAlign)) // size of image
	w(uint32(headerSize))
	w(uint32(0))                        // checksum: only drivers need one
	w(uint16(3))                        // console subsystem
	w(uint16(0x0020 | 0x0040 | 0x0100)) // high-entropy ASLR, dynamic base, NX; no absolute addresses to relocate
	w(uint64(0x100000))                 // stack reserve
	w(uint64(0x1000))                   // stack commit
	w(uint64(0x100000))                 // heap reserve
	w(uint64(0x1000))                   // heap commit
	w(uint32(0))                        // loader flags
	w(uint32(16))                       // data directories
	w(dirRVA)                           // export table
	w(exportSize)
	for i := 1; i < 16; i++ {
		w(uint64(0))
	}
	// Section header.
	var sname [8]byte
	copy(sname[:], ".text")
	out.Write(sname[:])
	w(virtualSize)
	w(uint32(sectionRVA))
	w(uint32(sec.Len())) // raw size
	w(uint32(headerSize))
	w(uint32(0)) // relocations
	w(uint32(0)) // line numbers
	w(uint16(0))
	w(uint16(0))
	w(uint32(0x60000020)) // code, execute, read
	for out.Len() < headerSize {
		out.WriteByte(0)
	}
	out.Write(sec.Bytes())
	return out.Bytes()
}

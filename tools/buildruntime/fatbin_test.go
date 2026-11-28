package main

import (
	"bytes"
	"encoding/binary"
	"strings"
	"testing"
)

func makeFatbinEntry(sm uint32, payload []byte) []byte {
	const ehsz = 64
	buf := make([]byte, ehsz+len(payload))
	binary.LittleEndian.PutUint16(buf[0:2], 2) // ELF/CUBIN
	binary.LittleEndian.PutUint32(buf[4:8], ehsz)
	binary.LittleEndian.PutUint64(buf[8:16], uint64(len(payload)))
	binary.LittleEndian.PutUint32(buf[28:32], sm)
	copy(buf[ehsz:], payload)
	return buf
}

func makeFatbinContainer(entries ...[]byte) []byte {
	var body bytes.Buffer
	for _, e := range entries {
		body.Write(e)
	}
	hdr := make([]byte, fatbinHeaderSize)
	binary.LittleEndian.PutUint32(hdr[0:4], fatbinMagic)
	binary.LittleEndian.PutUint16(hdr[4:6], fatbinVersion)
	binary.LittleEndian.PutUint16(hdr[6:8], fatbinHeaderSize)
	binary.LittleEndian.PutUint64(hdr[8:16], uint64(body.Len()))
	return append(hdr, body.Bytes()...)
}

func makeSyntheticPE(fatb []byte, signed bool) []byte {
	const headerSize = 0x400
	var out bytes.Buffer
	w := func(v any) { binary.Write(&out, binary.LittleEndian, v) }

	dos := make([]byte, 0x40)
	copy(dos, "MZ")
	binary.LittleEndian.PutUint32(dos[0x3C:], 0x40)
	out.Write(dos)
	out.WriteString("PE\x00\x00")
	// COFF header (20 bytes).
	w(uint16(0x8664))
	w(uint16(1))
	w(uint32(0))
	w(uint32(0))
	w(uint32(0))
	w(uint16(240))
	w(uint16(0x2022))
	// Optional header (240 bytes).
	opt := make([]byte, 240)
	binary.LittleEndian.PutUint16(opt[0:2], 0x20B)
	binary.LittleEndian.PutUint32(opt[64:68], 0x12345678) // non-zero checksum to verify clearing
	binary.LittleEndian.PutUint32(opt[108:112], 16)       // NumberOfRvaAndSizes
	if signed {
		binary.LittleEndian.PutUint32(opt[112+4*8:112+4*8+4], 0x1000)
		binary.LittleEndian.PutUint32(opt[112+4*8+4:112+4*8+8], 0x200)
	}
	out.Write(opt)
	// Section header (.nv_fatb).
	var sname [8]byte
	copy(sname[:], ".nv_fatb")
	out.Write(sname[:])
	w(uint32(len(fatb)))
	w(uint32(0x1000))
	w(uint32(len(fatb)))
	w(uint32(headerSize))
	w(uint32(0))
	w(uint32(0))
	w(uint16(0))
	w(uint16(0))
	w(uint32(0x40000040))
	for out.Len() < headerSize {
		out.WriteByte(0)
	}
	out.Write(fatb)
	return out.Bytes()
}

func TestPruneFatbinPE(t *testing.T) {
	e75 := makeFatbinEntry(75, bytes.Repeat([]byte{0x75}, 32))
	e80 := makeFatbinEntry(80, bytes.Repeat([]byte{0x80}, 40))
	e90 := makeFatbinEntry(90, bytes.Repeat([]byte{0x90}, 48))
	e120 := makeFatbinEntry(120, bytes.Repeat([]byte{0xC0}, 24))

	c1 := makeFatbinContainer(e75, e80, e90, e120)
	c2 := makeFatbinContainer(e90, e120)
	var fatb bytes.Buffer
	fatb.Write(c1)
	fatb.Write(make([]byte, 8)) // alignment gap like real torch_cuda.dll
	c2Off := fatb.Len()
	fatb.Write(c2)
	fatb.Write(make([]byte, 16)) // trailing zeros

	peBytes := makeSyntheticPE(fatb.Bytes(), false)
	origLen := len(peBytes)

	secBytes, saved, containers, err := pruneFatbinPE(peBytes, supportedSMs)
	if err != nil {
		t.Fatalf("pruneFatbinPE: %v", err)
	}
	if len(peBytes) != origLen {
		t.Fatalf("file length changed: %d -> %d", origLen, len(peBytes))
	}
	if containers != 2 || secBytes != int64(fatb.Len()) {
		t.Fatalf("got containers=%d secBytes=%d", containers, secBytes)
	}
	wantSaved := int64(len(e75) + len(e90) + len(e90))
	if saved != wantSaved {
		t.Fatalf("saved = %d, want %d", saved, wantSaved)
	}
	// Checksum cleared.
	if csum := binary.LittleEndian.Uint32(peBytes[0x40+24+64 : 0x40+24+68]); csum != 0 {
		t.Errorf("checksum = 0x%x, want 0", csum)
	}
	// Container 1 compacted at offset 0, container 2 still starts at c2Off!
	sec := peBytes[0x400:]
	if got := binary.LittleEndian.Uint64(sec[8:16]); got != uint64(len(e80)+len(e120)) {
		t.Errorf("c1 fat_size = %d, want %d", got, len(e80)+len(e120))
	}
	if !bytes.Equal(sec[16:16+len(e80)], e80) || !bytes.Equal(sec[16+len(e80):16+len(e80)+len(e120)], e120) {
		t.Error("c1 kept entries corrupted")
	}
	// Freed tail of c1 must be all zeros.
	for i := 16 + len(e80) + len(e120); i < len(c1); i++ {
		if sec[i] != 0 {
			t.Fatalf("c1 tail byte %d = 0x%x, want 0", i, sec[i])
		}
	}
	// Container 2 stays at exact c2Off.
	if m := binary.LittleEndian.Uint32(sec[c2Off : c2Off+4]); m != fatbinMagic {
		t.Fatalf("c2 magic moved/corrupted: 0x%x", m)
	}
	if got := binary.LittleEndian.Uint64(sec[c2Off+8 : c2Off+16]); got != uint64(len(e120)) {
		t.Errorf("c2 fat_size = %d, want %d", got, len(e120))
	}
	if !bytes.Equal(sec[c2Off+16:c2Off+16+len(e120)], e120) {
		t.Error("c2 kept entry corrupted")
	}
	// Re-running on already-pruned PE must be a clean no-op.
	_, saved2, containers2, err := pruneFatbinPE(peBytes, supportedSMs)
	if err != nil || saved2 != 0 || containers2 != 2 {
		t.Fatalf("second pass: saved=%d containers=%d err=%v", saved2, containers2, err)
	}
}

func TestPruneFatbinPERejectsSignedAndEmpty(t *testing.T) {
	c := makeFatbinContainer(makeFatbinEntry(80, make([]byte, 16)))
	if _, _, _, err := pruneFatbinPE(makeSyntheticPE(c, true), supportedSMs); err == nil || !strings.Contains(err.Error(), "signed") {
		t.Errorf("expected signed error, got %v", err)
	}
	c90 := makeFatbinContainer(makeFatbinEntry(90, make([]byte, 16)))
	if _, _, _, err := pruneFatbinPE(makeSyntheticPE(c90, false), supportedSMs); err == nil || !strings.Contains(err.Error(), "empty") {
		t.Errorf("expected empty container error, got %v", err)
	}
}

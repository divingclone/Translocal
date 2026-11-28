package main

import (
	"encoding/binary"
	"fmt"
	"log"
	"os"
	"path/filepath"
)

const (
	fatbinMagic      = 0xBA55ED50
	fatbinVersion    = 1
	fatbinHeaderSize = 16
)

// fatbinPrunedBinaries lists unsigned CUDA binaries whose .nv_fatb section
// includes code for unsupported or datacenter GPU architectures (Turing SM 75,
// Hopper SM 90, Blackwell datacenter SM 100/103). Pruning those entries
// in-place and zero-filling the freed tails preserves every PE address and
// relocation while shrinking the release ZIP by ~155 MiB.
var fatbinPrunedBinaries = []string{
	"torch/lib/torch_cuda.dll",
}

// supportedSMs are the CUDA compute capabilities Translocal supports:
// RTX 30 (SM 80/86), RTX 40 (SM 89, plus SM 86 binary compatibility),
// and RTX 50 (SM 120/121).
var supportedSMs = map[uint32]bool{
	80:  true,
	86:  true,
	89:  true,
	120: true,
	121: true,
}

func pruneFatbins(root string) error {
	sp := filepath.Join(root, "Lib", "site-packages")
	for _, rel := range fatbinPrunedBinaries {
		p := filepath.Join(sp, filepath.FromSlash(rel))
		before, saved, containers, err := pruneFatbinFile(p, supportedSMs)
		if err != nil {
			return fmt.Errorf("prune fatbin %s: %w", rel, err)
		}
		log.Printf("  pruned fatbin %-20s %8.1f MiB zeroed across %d containers (%.1f MiB section)",
			filepath.Base(p), float64(saved)/(1<<20), containers, float64(before)/(1<<20))
	}
	return nil
}

func pruneFatbinFile(path string, keepSM map[uint32]bool) (sectionBytes, savedBytes int64, containers int, err error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, 0, 0, err
	}
	sectionBytes, savedBytes, containers, err = pruneFatbinPE(data, keepSM)
	if err != nil {
		return 0, 0, 0, err
	}
	if savedBytes > 0 {
		if err := os.WriteFile(path, data, 0o644); err != nil {
			return 0, 0, 0, err
		}
	}
	return sectionBytes, savedBytes, containers, nil
}

// pruneFatbinPE compacts every CUDA fatbin container in the PE image's .nv_fatb
// section in-place, retaining only entries whose SM architecture is in keepSM.
// Each container stays at its original offset so all PE RVAs and relocations
// remain untouched; freed bytes at the end of each container are zero-filled so
// ZIP Deflate compresses them away.
func pruneFatbinPE(data []byte, keepSM map[uint32]bool) (sectionBytes, savedBytes int64, containers int, err error) {
	if len(data) < 0x40 || data[0] != 'M' || data[1] != 'Z' {
		return 0, 0, 0, fmt.Errorf("not a PE file")
	}
	peOff := int(binary.LittleEndian.Uint32(data[0x3C:0x40]))
	if peOff < 0 || peOff+24+240 > len(data) || string(data[peOff:peOff+4]) != "PE\x00\x00" {
		return 0, 0, 0, fmt.Errorf("invalid PE header")
	}
	optOff := peOff + 24
	optMagic := binary.LittleEndian.Uint16(data[optOff : optOff+2])
	if optMagic != 0x20B { // PE32+
		return 0, 0, 0, fmt.Errorf("expected PE32+ optional header, got 0x%x", optMagic)
	}
	// Refuse to modify Authenticode-signed binaries (DataDirectory[4] = Security).
	secDirOff := optOff + 112 + 4*8
	if secDirOff+8 <= len(data) {
		secRVA := binary.LittleEndian.Uint32(data[secDirOff : secDirOff+4])
		secSize := binary.LittleEndian.Uint32(data[secDirOff+4 : secDirOff+8])
		if secRVA != 0 || secSize != 0 {
			return 0, 0, 0, fmt.Errorf("refusing to modify signed PE binary")
		}
	}

	numSections := int(binary.LittleEndian.Uint16(data[peOff+6 : peOff+8]))
	optSize := int(binary.LittleEndian.Uint16(data[peOff+20 : peOff+22]))
	secTableOff := optOff + optSize

	var rawOff, rawSize uint32
	found := false
	for i := 0; i < numSections; i++ {
		o := secTableOff + i*40
		if o+40 > len(data) {
			return 0, 0, 0, fmt.Errorf("truncated section table")
		}
		name := trimNull(data[o : o+8])
		if name == ".nv_fatb" {
			rawSize = binary.LittleEndian.Uint32(data[o+16 : o+20])
			rawOff = binary.LittleEndian.Uint32(data[o+20 : o+24])
			found = true
			break
		}
	}
	if !found {
		return 0, 0, 0, fmt.Errorf("missing .nv_fatb section")
	}
	start := int(rawOff)
	end := start + int(rawSize)
	if start < 0 || end > len(data) || end < start {
		return 0, 0, 0, fmt.Errorf(".nv_fatb section out of bounds")
	}

	pos := start
	for pos < end {
		// Skip zero alignment/trailing padding between containers.
		if data[pos] == 0 {
			pos++
			continue
		}
		if pos+fatbinHeaderSize > end {
			return 0, 0, 0, fmt.Errorf("unexpected non-zero trailing bytes at .nv_fatb+0x%x", pos-start)
		}
		magic := binary.LittleEndian.Uint32(data[pos : pos+4])
		ver := binary.LittleEndian.Uint16(data[pos+4 : pos+6])
		hsz := int(binary.LittleEndian.Uint16(data[pos+6 : pos+8]))
		fsz := binary.LittleEndian.Uint64(data[pos+8 : pos+16])
		if magic != fatbinMagic || ver != fatbinVersion || hsz != fatbinHeaderSize {
			return 0, 0, 0, fmt.Errorf("unexpected fatbin header at .nv_fatb+0x%x (magic=0x%x ver=%d hsz=%d)", pos-start, magic, ver, hsz)
		}
		entryStart := pos + hsz
		entryEnd := entryStart + int(fsz)
		if int(fsz) < 0 || entryEnd > end || entryEnd < entryStart {
			return 0, 0, 0, fmt.Errorf("fatbin container at .nv_fatb+0x%x overflows section", pos-start)
		}

		// First pass: validate every entry and collect kept ranges.
		type span struct{ off, length int }
		var kept []span
		epos := entryStart
		for epos < entryEnd {
			if epos+32 > entryEnd {
				return 0, 0, 0, fmt.Errorf("truncated fatbin entry header at .nv_fatb+0x%x", epos-start)
			}
			ehsz := int(binary.LittleEndian.Uint32(data[epos+4 : epos+8]))
			psz := binary.LittleEndian.Uint64(data[epos+8 : epos+16])
			sm := binary.LittleEndian.Uint32(data[epos+28 : epos+32])
			total := ehsz + int(psz)
			if ehsz < 32 || int(psz) < 0 || total <= 0 || epos+total > entryEnd {
				return 0, 0, 0, fmt.Errorf("malformed fatbin entry at .nv_fatb+0x%x (ehsz=%d psz=%d)", epos-start, ehsz, psz)
			}
			if keepSM[sm] {
				kept = append(kept, span{epos, total})
			}
			epos += total
		}
		if epos != entryEnd {
			return 0, 0, 0, fmt.Errorf("fatbin entry sizes do not sum to container size at .nv_fatb+0x%x", pos-start)
		}
		if len(kept) == 0 {
			return 0, 0, 0, fmt.Errorf("fatbin container %d at .nv_fatb+0x%x would become empty", containers, pos-start)
		}

		// Second pass: compact kept entries in-place, update fat_size, zero tail.
		dst := entryStart
		for _, s := range kept {
			if dst != s.off {
				copy(data[dst:dst+s.length], data[s.off:s.off+s.length])
			}
			dst += s.length
		}
		newSize := uint64(dst - entryStart)
		if newSize < fsz {
			binary.LittleEndian.PutUint64(data[pos+8:pos+16], newSize)
			clear(data[dst:entryEnd])
			savedBytes += int64(fsz - newSize)
		}
		containers++
		pos = entryEnd
	}
	if containers == 0 {
		return 0, 0, 0, fmt.Errorf("no fatbin containers found in .nv_fatb")
	}

	// Clear any stale PE optional-header CheckSum (offset 64 in optional header).
	if savedBytes > 0 {
		binary.LittleEndian.PutUint32(data[optOff+64:optOff+68], 0)
	}
	return int64(rawSize), savedBytes, containers, nil
}

func trimNull(b []byte) string {
	for i, c := range b {
		if c == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}

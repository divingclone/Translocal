package main

import (
	"archive/zip"
	"fmt"
	"io"
	"io/fs"
	"log"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

type siteAction int

const (
	siteArchive siteAction = iota
	siteKeepOnDisk
	siteDrop
)

// fixedZipTime keeps inner archive entries deterministic across builds.
var fixedZipTime = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

var siteDropTrees = []string{
	"vllm/model_executor/layers/fused_moe/configs",
	"vllm/model_executor/layers/quantization/utils/configs",
	"vllm/kernels/helion/configs",
	"tvm_ffi/include",
	"tvm_ffi/src",
	"tvm_ffi/cmake",
	"tvm_ffi/cython",
	"pkg_resources/tests",
}

var siteDropDistInfoFiles = []string{
	"INSTALLER", "REQUESTED", "WHEEL", "RECORD", "direct_url.json",
}

// siteKeepFiles are non-Python data or template files opened directly by path
// relative to __file__ at run time.
var siteKeepFiles = []string{
	"transformers/models/.translocal-exports.json",
	"torch/_inductor/codegen/aoti_runtime/interface.cpp",
	"torch/_inductor/script.ld",
	"torch/csrc/inductor/aoti_runtime/model.h",
	"torch/_dynamo/graph_break_registry.json",
	"certifi/cacert.pem",
	"compressed_tensors/transform/utils/hadamards.safetensors",
	"astor/VERSION",
}

var siteKeepTrees = []string{
	"triton",
	"translocal_vllm",
	"vllm/transformers_utils/chat_templates",
	"vllm/model_executor/layers/mamba/ops/configs/selective_state_update",
	"lark/grammars",
}

// classifySiteFile decides whether a file relative to Lib/site-packages
// (slash-separated) is dropped, kept on disk, or archived into translocal-site.zip.
func classifySiteFile(rel string) siteAction {
	rel = strings.ReplaceAll(rel, "\\", "/")
	base := path.Base(rel)
	ext := strings.ToLower(path.Ext(rel))

	// Bytecode caches and type stubs/markers are never needed on disk or in the archive.
	if base == "__pycache__" || strings.Contains(rel, "/__pycache__/") {
		return siteDrop
	}
	switch ext {
	case ".pyc", ".pyo", ".pyi", ".pxd", ".pyx", ".pxi":
		return siteDrop
	}
	if base == "py.typed" {
		return siteDrop
	}

	// .dist-info metadata lives inside translocal-site.zip (discovered by importlib.metadata).
	if top, name, ok := strings.Cut(rel, "/"); ok && strings.HasSuffix(top, ".dist-info") {
		if slices.Contains(siteDropDistInfoFiles, name) {
			return siteDrop
		}
		return siteArchive
	}

	for _, p := range siteDropTrees {
		if rel == p || strings.HasPrefix(rel, p+"/") {
			return siteDrop
		}
	}

	// Keep specific runtime-read files before generic extension rules.
	if slices.Contains(siteKeepFiles, rel) {
		return siteKeepOnDisk
	}
	for _, p := range siteKeepTrees {
		if rel == p || strings.HasPrefix(rel, p+"/") {
			return siteKeepOnDisk
		}
	}
	if strings.HasPrefix(rel, "torch/_inductor/kernel/") && ext == ".jinja" {
		return siteKeepOnDisk
	}
	if strings.HasPrefix(rel, "sentencepiece/") && ext == ".bin" {
		return siteKeepOnDisk
	}

	// Drop build-time C/C++ sources, headers, and unused launchers outside triton/.
	if strings.HasPrefix(rel, "setuptools/") && ext == ".exe" {
		return siteDrop
	}
	if strings.HasPrefix(rel, "numpy/") && (ext == ".lib" || ext == ".exp" || ext == ".h" || ext == ".c" || ext == ".pc") {
		return siteDrop
	}
	if strings.HasPrefix(rel, "torchgen/") && (ext == ".cpp" || ext == ".h" || ext == ".cu" || ext == ".bzl" || ext == ".bazel") {
		return siteDrop
	}
	if (strings.HasPrefix(rel, "zmq/") || strings.HasPrefix(rel, "fastsafetensors/") ||
		strings.HasPrefix(rel, "multidict/") || strings.HasPrefix(rel, "sentencepiece/")) &&
		(ext == ".h" || ext == ".hpp" || ext == ".c" || ext == ".cc" || ext == ".cpp") {
		return siteDrop
	}

	// Top-level .pth hooks must sit on disk so site.py executes them at startup.
	if !strings.Contains(rel, "/") && ext == ".pth" {
		return siteKeepOnDisk
	}

	// Native binaries must stay on disk for Windows LoadLibrary / process spawn.
	switch ext {
	case ".pyd", ".dll", ".exe", ".so", ".def", ".a", ".bc", ".lib":
		return siteKeepOnDisk
	}

	return siteArchive
}

// compactRuntime builds a low-file-count copy of srcRuntime in dstRuntime:
//   - Lib/ (stdlib)             -> python312.zip (uncompressed STORE)
//   - Lib/site-packages/ (.py, .dist-info, pure-Python data) -> translocal-site.zip (STORE)
//   - triton-kernels/           -> triton-kernels.zip (STORE)
//
// Inner archives use STORE so runtime reads are zero-decompression mmap slices
// while the outer release ZIP compresses everything together with full dictionary sharing.
func compactRuntime(srcRuntime, dstRuntime, kernelZip string) error {
	if err := os.MkdirAll(dstRuntime, 0o755); err != nil {
		return err
	}

	// 1. Copy top-level files and non-Lib/non-triton-kernels directories.
	entries, err := os.ReadDir(srcRuntime)
	if err != nil {
		return err
	}
	for _, e := range entries {
		name := e.Name()
		srcPath := filepath.Join(srcRuntime, name)
		dstPath := filepath.Join(dstRuntime, name)
		switch name {
		case "Lib", "triton-kernels", "triton-kernels.zip", "python312.zip", "translocal-site.zip", "translocal-site.idx":
			continue
		}
		if e.IsDir() {
			if err := copyDirFiltered(srcPath, dstPath); err != nil {
				return err
			}
		} else {
			if err := copyFile(srcPath, dstPath); err != nil {
				return err
			}
		}
	}

	// 2. Archive stdlib (Lib/ excluding site-packages, lib2to3, __pycache__) into python312.zip
	//    with precompiled .pyc alongside .py so cold stdlib imports skip compilation while
	//    inspect.getsource() still has full source.
	stdlibZipPath := filepath.Join(dstRuntime, "python312.zip")
	stdlibCount, err := buildStdlibZip(srcRuntime, filepath.Join(srcRuntime, "Lib"), stdlibZipPath)
	if err != nil {
		return fmt.Errorf("build python312.zip: %w", err)
	}

	// 3. Partition Lib/site-packages into translocal-site.zip + minimal on-disk files.
	srcSite := filepath.Join(srcRuntime, "Lib", "site-packages")
	dstSite := filepath.Join(dstRuntime, "Lib", "site-packages")
	if err := os.MkdirAll(dstSite, 0o755); err != nil {
		return err
	}
	siteZipPath := filepath.Join(dstRuntime, "translocal-site.zip")
	archivedSite, keptSite, droppedSite, err := packSitePackages(srcSite, dstSite, siteZipPath)
	if err != nil {
		return fmt.Errorf("pack site-packages: %w", err)
	}

	// 4. Prebuild translocal-site.idx so startup maps the zip archives via marshal.loads
	//    in a few milliseconds instead of parsing the central directory in Python.
	if err := buildZipIndex(srcRuntime, dstRuntime); err != nil {
		return fmt.Errorf("build translocal-site.idx: %w", err)
	}

	// 5. Bundle pre-warmed Triton kernels as a single uncompressed triton-kernels.zip.
	dstKernelZip := filepath.Join(dstRuntime, "triton-kernels.zip")
	kernelCount := 0
	switch {
	case kernelZip != "":
		if err := copyFile(kernelZip, dstKernelZip); err != nil {
			return fmt.Errorf("copy staged triton-kernels.zip: %w", err)
		}
		kernelCount = countZipEntries(dstKernelZip)
	case fileExists(filepath.Join(srcRuntime, "triton-kernels.zip")):
		if err := copyFile(filepath.Join(srcRuntime, "triton-kernels.zip"), dstKernelZip); err != nil {
			return fmt.Errorf("copy triton-kernels.zip: %w", err)
		}
		kernelCount = countZipEntries(dstKernelZip)
	case dirExists(filepath.Join(srcRuntime, "triton-kernels")):
		n, err := zipDirStored(filepath.Join(srcRuntime, "triton-kernels"), dstKernelZip)
		if err != nil {
			return fmt.Errorf("build triton-kernels.zip: %w", err)
		}
		kernelCount = n
	}

	log.Printf("compacted runtime: stdlib=%d->python312.zip, site=%d->translocal-site.zip (%d on disk, %d dropped), triton-kernels=%d->triton-kernels.zip",
		stdlibCount, archivedSite, keptSite, droppedSite, kernelCount)
	return nil
}

func buildStdlibZip(srcRuntime, srcLib, dstZip string) (int, error) {
	// Use the runtime's own Python interpreter to emit valid 3.12 .pyc headers
	// alongside .py sources inside an uncompressed (STORE) python312.zip.
	const script = `
import importlib._bootstrap_external as _be
import importlib.util as _util
import os, sys, zipfile

src_lib, dst_zip = sys.argv[1], sys.argv[2]
fixed_time = (2026, 1, 1, 0, 0, 0)
count = 0
with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_STORED) as zf:
    for root, dirs, files in os.walk(src_lib):
        rel_dir = os.path.relpath(root, src_lib)
        if rel_dir == ".":
            dirs[:] = sorted(d for d in dirs if d not in ("site-packages", "lib2to3", "__pycache__"))
        else:
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fn in sorted(files):
            low = fn.lower()
            if low.endswith((".pyc", ".pyo", ".pyi")):
                continue
            full = os.path.join(root, fn)
            rel = fn if rel_dir == "." else rel_dir.replace("\\", "/") + "/" + fn
            raw = open(full, "rb").read()
            zi = zipfile.ZipInfo(rel, date_time=fixed_time)
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, raw)
            count += 1
            if low.endswith(".py"):
                try:
                    code = compile(raw, rel, "exec", dont_inherit=True)
                    pyc = _be._code_to_hash_pyc(code, _util.source_hash(raw), checked=False)
                except SyntaxError:
                    continue
                zpyc = zipfile.ZipInfo(rel[:-3] + ".pyc", date_time=fixed_time)
                zpyc.compress_type = zipfile.ZIP_STORED
                zf.writestr(zpyc, pyc)
print(count)
`
	cmd := exec.Command(filepath.Join(srcRuntime, "python.exe"), "-I", "-c", script, srcLib, dstZip)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return 0, fmt.Errorf("%w: %s", err, strings.TrimSpace(string(out)))
	}
	var count int
	fmt.Sscanf(strings.TrimSpace(string(out)), "%d", &count)
	return count, nil
}

func buildZipIndex(srcRuntime, dstRuntime string) error {
	cmd := exec.Command(filepath.Join(srcRuntime, "python.exe"), "-I", "-c",
		"import sys, translocal_vllm.code_bundle as cb; cb.build_zip_index(sys.argv[1])", dstRuntime)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	return cmd.Run()
}

func pydShadowedPyPath(relSlash string) (string, bool) {
	if !strings.HasSuffix(strings.ToLower(relSlash), ".pyd") {
		return "", false
	}
	dir := path.Dir(relSlash)
	base := path.Base(relSlash)
	stem, _, _ := strings.Cut(base, ".")
	if stem == "" {
		return "", false
	}
	if dir == "." {
		return stem + ".py", true
	}
	return dir + "/" + stem + ".py", true
}

func packSitePackages(srcSite, dstSite, dstZip string) (archived, kept, dropped int, err error) {
	// CPython's FileFinder always prefers a compiled .pyd extension over a
	// sibling .py file of the same module name (e.g. zmq/backend/cython/_zmq.pyd
	// over _zmq.py, or mypyc-compiled charset_normalizer/md.cp312-win_amd64.pyd).
	// Skip shadowed .py files so our MetaPathFinder never preempts the .pyd.
	shadowedPy := map[string]bool{}
	if walkErr := filepath.WalkDir(srcSite, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(srcSite, p)
		relSlash := filepath.ToSlash(rel)
		if classifySiteFile(relSlash) == siteKeepOnDisk {
			if pyPath, ok := pydShadowedPyPath(relSlash); ok {
				shadowedPy[pyPath] = true
			}
		}
		return nil
	}); walkErr != nil {
		return 0, 0, 0, walkErr
	}

	f, err := os.Create(dstZip)
	if err != nil {
		return 0, 0, 0, err
	}
	zw := zip.NewWriter(f)
	err = filepath.WalkDir(srcSite, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if p == srcSite {
			return nil
		}
		rel, _ := filepath.Rel(srcSite, p)
		relSlash := filepath.ToSlash(rel)
		if d.IsDir() {
			if d.Name() == "__pycache__" {
				return filepath.SkipDir
			}
			for _, dropDir := range siteDropTrees {
				if relSlash == dropDir {
					return filepath.SkipDir
				}
			}
			return nil
		}
		if shadowedPy[relSlash] {
			dropped++
			return nil
		}
		switch classifySiteFile(relSlash) {
		case siteDrop:
			dropped++
			return nil
		case siteKeepOnDisk:
			kept++
			return copyFile(p, filepath.Join(dstSite, rel))
		default:
			archived++
			return addStoredFile(zw, p, relSlash)
		}
	})
	if err != nil {
		zw.Close()
		f.Close()
		return 0, 0, 0, err
	}
	if err := zw.Close(); err != nil {
		f.Close()
		return 0, 0, 0, err
	}
	return archived, kept, dropped, f.Close()
}

func zipDirStored(srcDir, dstZip string) (int, error) {
	f, err := os.Create(dstZip)
	if err != nil {
		return 0, err
	}
	zw := zip.NewWriter(f)
	count := 0
	err = filepath.WalkDir(srcDir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(srcDir, p)
		count++
		return addStoredFile(zw, p, filepath.ToSlash(rel))
	})
	if err != nil {
		zw.Close()
		f.Close()
		return 0, err
	}
	if err := zw.Close(); err != nil {
		f.Close()
		return 0, err
	}
	return count, f.Close()
}

func addStoredFile(zw *zip.Writer, src, name string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	h := &zip.FileHeader{
		Name:     name,
		Method:   zip.Store,
		Modified: fixedZipTime,
	}
	w, err := zw.CreateHeader(h)
	if err != nil {
		return err
	}
	_, err = io.Copy(w, in)
	return err
}

func copyDirFiltered(src, dst string) error {
	return filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == "__pycache__" {
				return filepath.SkipDir
			}
			return nil
		}
		rel, _ := filepath.Rel(src, p)
		return copyFile(p, filepath.Join(dst, rel))
	})
}

func copyFile(src, dst string) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}

func dirExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.IsDir()
}

func countZipEntries(zipPath string) int {
	r, err := zip.OpenReader(zipPath)
	if err != nil {
		return 0
	}
	defer r.Close()
	return len(r.File)
}

// verifyCompactRuntime runs a smoke check inside the compacted runtime before
// zipping it, ensuring imports, inspect.getsource, importlib.metadata,
// importlib.resources, ModelRegistry cache hashing, AOT source checksums,
// TranslationKernelCache and triton_key all behave identically to srcRuntime.
func verifyCompactRuntime(srcRuntime, compactRuntime string) error {
	log.Println("verifying compacted runtime")
	srcKeyCmd := exec.Command(filepath.Join(srcRuntime, "python.exe"), "-I", "-c",
		"from triton.runtime.cache import triton_key; print(triton_key())")
	srcKeyOut, err := srcKeyCmd.Output()
	if err != nil {
		return fmt.Errorf("read source triton_key: %w", err)
	}
	expectedTritonKey := strings.TrimSpace(string(srcKeyOut))

	script := `
import importlib.metadata as meta
import importlib.resources as res
import inspect
import json
import os
import sys

import torch
import vllm
import translocal_vllm
import transformers
import openai
import sympy
import jsonschema_specifications

# 1. Verify bundled archive loaders are active and inspect.getsource works across
#    hot modules (translocal-code.bin), cold modules (translocal-site.zip), and stdlib (python312.zip).
import multiprocessing.popen_spawn_win32
import urllib.request
import vllm.model_executor.models.qwen3_5 as q35
import openai.types.chat.chat_completion as cc
assert len(inspect.getsource(q35)) > 1000, "missing source for hot vllm module"
assert len(inspect.getsource(cc)) > 200, "missing source for cold openai module"
assert len(inspect.getsource(json)) > 200, "missing source for stdlib json module"

# 2. Verify importlib.metadata discovers distributions and entry points from translocal-site.zip.
assert meta.version("torch"), "missing torch metadata"
assert meta.version("vllm"), "missing vllm metadata"
eps = {ep.name for ep in meta.entry_points().select(group="vllm.general_plugins")}
assert "translocal" in eps, f"missing translocal plugin entry point: {eps}"
t_eps = {ep.name for ep in meta.entry_points().select(group="triton.backends")}
assert "nvidia" in t_eps, f"missing triton nvidia backend entry point: {t_eps}"

# 3. Verify importlib.resources works for archived pure-Python data files.
schemas = list(res.files("jsonschema_specifications").joinpath("schemas").iterdir())
assert len(schemas) >= 2, f"missing jsonschema_specifications schemas: {schemas}"

# 4. Verify vLLM Mega AOT source checksum, IR op hash_source, and dynamo backend discovery.
from pathlib import Path
from torch._dynamo.backends.registry import list_backends
from vllm.compilation.caching import _compute_code_hash, _compute_code_hash_with_content
from vllm.ir.util import hash_source
q35_file = inspect.getfile(q35)
assert _compute_code_hash({q35_file}) == _compute_code_hash_with_content({q35_file: inspect.getsource(q35)}), \
    "AOT source checksum mismatch for archived qwen3_5.py"
assert len(hash_source(Path(q35_file))) == 64, "hash_source failed on archived Path"
assert "inductor" in list_backends(exclude_tags=()), "dynamo backend discovery missed inductor"

# 5. Verify ModelRegistry bundled modelinfos cache hit works on archived model sources.
translocal_vllm.register()
from vllm import ModelRegistry
for arch in ("HunYuanDenseV1ForCausalLM", "Qwen3_5ForConditionalGeneration", "Qwen3_5MTP"):
    m = ModelRegistry.models[arch]
    info = m.inspect_model_cls()
    assert info is not None, f"inspect_model_cls failed for {arch}"

# 6. Verify triton_key matches the uncompacted source runtime byte-for-byte.
from triton.runtime.cache import triton_key
got_key = triton_key()
expected_key = sys.argv[1]
assert got_key == expected_key, f"triton_key changed after compaction: {got_key[:32]} != {expected_key[:32]}"

# 7. Verify bundled triton-kernels.zip is recognized if present.
from translocal_vllm.triton_cache import TranslationKernelCache
zip_path = os.path.join(sys.prefix, "triton-kernels.zip")
if os.path.isfile(zip_path):
    assert TranslationKernelCache._zip_store is not None and len(TranslationKernelCache._zip_store._names) > 0, \
        "TranslationKernelCache failed to open triton-kernels.zip"

print("compact runtime verified:", torch.__version__, vllm.__version__, "cuda:", torch.cuda.is_available())
`
	cmd := exec.Command(filepath.Join(compactRuntime, "python.exe"), "-I", "-c", script, expectedTritonKey)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("compact runtime verification failed: %w", err)
	}
	return nil
}

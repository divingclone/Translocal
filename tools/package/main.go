// Command package builds the portable release ZIP: Translocal.exe, compiled
// by MyGo with its icon and version, the runtime folder and a short readme.
// An optional warm-up cache supplies portable Triton kernel binaries.
//
//	go run ./tools/package -runtime runtime -out dist
package main

import (
	"archive/zip"
	"compress/flate"
	_ "embed"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// githubLimit is the largest file a GitHub release accepts.
const githubLimit = 2 << 30

//go:embed triton_kernels.py
var stageKernels string

const readme = `Translocal %s
==============

在本机 NVIDIA 显卡上运行翻译模型，提供高吞吐 OpenAI 兼容 API 和内置翻译窗口。
项目主页与使用文档：https://github.com/divingclone/Translocal

使用方法
1. 把整个文件夹直接解压到最终位置，路径要短，例如 D:\Translocal（不要只复制 Translocal.exe）。
   运行环境约有 1.7 万个小文件：用 7-Zip 或 Bandizip 解压比 Windows 自带的快得多；
   解压后在同一个盘里剪切或重命名文件夹是瞬间完成的，换盘则要逐个复制，
   这时用 robocopy D:\Translocal E:\Translocal /E /MT:32 比资源管理器快。
2. 运行 Translocal.exe。首次运行如遇 Windows SmartScreen 提示，点击“更多信息 → 仍要运行”即可。
   在“模型”页下载一个模型。
3. 在“服务”页启动服务。首次启动需要编译，可能要几十秒到几分钟；之后会快很多。
4. 在“翻译”页翻译文本，或让沉浸式翻译等程序调用 http://127.0.0.1:18080/v1（模型名 translocal）。

系统要求
- Windows 10/11 64 位
- NVIDIA RTX 30 系列或更新的显卡（Hy-MT3 / Hy-MT2 需 4 GB 显存，Index-Translate 需 6 GB），以及支持 CUDA 13 的最新驱动

文件夹说明
- runtime\  Python 与 vLLM 运行环境
- models\   下载的模型（首次下载后生成，可在设置中更改位置）
- data\     设置、日志和编译缓存

删除整个文件夹即可卸载。按 Shift+Delete 直接删除（不进回收站）会快很多，
最快的是在命令提示符里运行 rmdir /s /q D:\Translocal。
`

func main() {
	runtimeDir := flag.String("runtime", "runtime", "built runtime folder")
	kernels := flag.String("triton-cache", "", "bundle CUDA kernels from a trusted release warm-up's data/cache/t")
	out := flag.String("out", "dist", "output folder")
	flag.Parse()
	log.SetFlags(0)
	if err := build(*runtimeDir, *out, *kernels); err != nil {
		log.Fatal("package: ", err)
	}
}

func build(runtimeDir, out, kernels string) error {
	var cfg struct{ Version string }
	data, err := os.ReadFile("mygo.json")
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return err
	}
	if _, err := os.Stat(filepath.Join(runtimeDir, "translocal-runtime.json")); err != nil {
		return fmt.Errorf("%s is not a built runtime (run tools/buildruntime first)", runtimeDir)
	}

	exeDir, err := os.MkdirTemp("", "translocal-exe-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(exeDir)
	kernelDir := filepath.Join(exeDir, "triton-kernels")
	if kernels != "" {
		if _, err := os.Stat(filepath.Join(runtimeDir, "Lib", "site-packages", "translocal_vllm", "triton_cache.py")); err != nil {
			return fmt.Errorf("runtime lacks the bundled kernel loader: %w", err)
		}
		cmd := exec.Command(filepath.Join(runtimeDir, "python.exe"), "-I", "-c", stageKernels, kernels, kernelDir)
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		if err := cmd.Run(); err != nil {
			return err
		}
	}
	log.Println("building Translocal.exe")
	cmd := exec.Command("go", "tool", "mygo", "build", "-skip-installer", "-o", exeDir)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("mygo build: %w", err)
	}
	app := filepath.Join(exeDir, "windows-amd64")
	if _, err := os.Stat(filepath.Join(app, "Translocal.exe")); err != nil {
		return fmt.Errorf("mygo build did not produce Translocal.exe in %s", app)
	}

	name := fmt.Sprintf("Translocal-%s-windows-x64", cfg.Version)
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	zipPath := filepath.Join(out, name+".zip")
	f, err := os.Create(zipPath)
	if err != nil {
		return err
	}
	zw := zip.NewWriter(f)
	zw.RegisterCompressor(zip.Deflate, func(w io.Writer) (io.WriteCloser, error) {
		return flate.NewWriter(w, flate.BestCompression)
	})
	start := time.Now()
	root := "Translocal/" // the archive unpacks into one folder
	files := 0
	add := func(src, dst string) error {
		return filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				if kernels != "" && src == runtimeDir && p == filepath.Join(src, "triton-kernels") {
					return filepath.SkipDir // replaced with the requested warm-up set below
				}
				// __pycache__ is kept: it holds bytecode for the modules the
				// code bundle (translocal-code.bin) does not cover.
				return nil
			}
			rel, _ := filepath.Rel(src, p)
			files++
			return addFile(zw, p, root+filepath.ToSlash(filepath.Join(dst, rel)))
		})
	}
	log.Println("compressing")
	if err := add(app, "."); err != nil {
		return err
	}
	if err := add(runtimeDir, "runtime"); err != nil {
		return err
	}
	if kernels != "" {
		if err := add(kernelDir, "runtime/triton-kernels"); err != nil {
			return err
		}
	}
	// Translocal's own licence; the runtime's packages keep theirs in their
	// .dist-info folders.
	if err := addFile(zw, "LICENSE", root+"LICENSE.txt"); err != nil {
		return err
	}
	// An ASCII name: some unzip tools garble others.
	w, err := zw.CreateHeader(&zip.FileHeader{Name: root + "README.txt", Method: zip.Deflate, Modified: time.Now()})
	if err != nil {
		return err
	}
	// Notepad expects Windows line endings.
	io.WriteString(w, strings.ReplaceAll(fmt.Sprintf(readme, cfg.Version), "\n", "\r\n"))
	if err := zw.Close(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	st, _ := os.Stat(zipPath)
	log.Printf("%s: %d files, %.2f GiB, %s", zipPath, files+1, float64(st.Size())/(1<<30), time.Since(start).Round(time.Second))
	if st.Size() > githubLimit {
		log.Printf("warning: larger than the 2 GiB a GitHub release file may be")
	}
	return nil
}

func addFile(zw *zip.Writer, src, name string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	info, err := in.Stat()
	if err != nil {
		return err
	}
	h, err := zip.FileInfoHeader(info)
	if err != nil {
		return err
	}
	h.Name, h.Method = name, zip.Deflate
	w, err := zw.CreateHeader(h)
	if err != nil {
		return err
	}
	_, err = io.Copy(w, in)
	return err
}

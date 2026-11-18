// Package config locates the portable app folder and stores user settings.
package config

import (
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// Paths is the portable layout: everything lives next to the executable,
// so the folder can be moved or deleted as a whole.
//
//	Translocal.exe
//	runtime/   bundled Python + vLLM
//	models/    downloaded models (location configurable)
//	data/      settings.json, logs/, cache/
type Paths struct {
	Root    string
	Runtime string
	Data    string
	Logs    string
	Cache   string
}

// Locate returns the app folder: TRANSLOCAL_HOME if set (for development),
// otherwise the folder of the executable.
func Locate() (Paths, error) {
	root := os.Getenv("TRANSLOCAL_HOME")
	if root == "" {
		exe, err := os.Executable()
		if err != nil {
			return Paths{}, err
		}
		root = filepath.Dir(exe)
	}
	root, err := filepath.Abs(root)
	if err != nil {
		return Paths{}, err
	}
	data := filepath.Join(root, "data")
	return Paths{
		Root:    root,
		Runtime: filepath.Join(root, "runtime"),
		Data:    data,
		Logs:    filepath.Join(data, "logs"),
		Cache:   filepath.Join(data, "cache"),
	}, nil
}

// SettingsFile is the path of settings.json.
func (p Paths) SettingsFile() string { return filepath.Join(p.Data, "settings.json") }

// Settings are the user's choices. Zero values mean "automatic" where noted.
type Settings struct {
	Model       string  `json:"model"`      // active model ID; empty until one is downloaded
	GPU         string  `json:"gpu"`        // GPU UUID; empty = the one with most free memory
	VRAMGiB     float64 `json:"vramGiB"`    // VRAM budget; 0 = automatic
	ContextLen  int     `json:"contextLen"` // max tokens per request; 0 = model default
	MaxSeqs     int     `json:"maxSeqs"`    // max concurrent requests; 0 = default
	LowLatency  bool    `json:"lowLatency"` // speculative decoding with the model's MTP head, if it has one
	StartupMode int     `json:"startupMode"`
	Port        int     `json:"port"`
	LAN         bool    `json:"lan"`       // listen on all interfaces instead of 127.0.0.1
	APIKey      string  `json:"apiKey"`    // empty = no authentication (local only)
	AutoStart   bool    `json:"autoStart"` // start the service when the app opens
	SaveLogs    bool    `json:"saveLogs"`  // also write service output to data/logs; off = memory only
	ModelsDir   string  `json:"modelsDir"` // empty = <app>/models
	Mirror      string  `json:"mirror"`    // download source: auto, huggingface, hf-mirror
	SourceLang  string  `json:"sourceLang"`
	TargetLang  string  `json:"targetLang"`
}

// Mirrors are the accepted download sources.
var Mirrors = []string{"auto", "huggingface", "hf-mirror"}

const (
	StartupAuto       = 0
	StartupThroughput = 2 // Persisted in settings.json. The retired mode used 1.
)

// Defaults returns the settings of a fresh install.
func Defaults() Settings {
	return Settings{Port: 18080, AutoStart: true, Mirror: "auto", TargetLang: "zh"}
}

// Normalize repairs values a user could not have chosen in the UI, such as
// a hand-edited file, so the rest of the app can trust them.
func (s *Settings) Normalize() {
	d := Defaults()
	if s.StartupMode != StartupThroughput {
		s.StartupMode = StartupAuto
	}
	if s.Port < 1024 || s.Port > 65535 {
		s.Port = d.Port
	}
	if s.VRAMGiB < 0 || s.VRAMGiB > 1024 {
		s.VRAMGiB = 0
	}
	if s.ContextLen != 0 && (s.ContextLen < 1024 || s.ContextLen > 262144) {
		s.ContextLen = 0
	}
	if s.MaxSeqs < 0 || s.MaxSeqs > 1024 {
		s.MaxSeqs = 0
	}
	valid := false
	for _, m := range Mirrors {
		valid = valid || s.Mirror == m
	}
	if !valid {
		s.Mirror = d.Mirror
	}
	if s.TargetLang == "" {
		s.TargetLang = d.TargetLang
	}
	if s.LAN && s.APIKey == "" {
		s.APIKey = NewAPIKey() // never expose the API to the network unauthenticated
	}
}

// ModelsFolder returns the folder holding downloaded models.
func (s Settings) ModelsFolder(p Paths) string {
	if s.ModelsDir != "" {
		return s.ModelsDir
	}
	return filepath.Join(p.Root, "models")
}

// Load reads settings, falling back to defaults for a missing file. A file
// that cannot be parsed is reported so the user's settings are not silently
// replaced.
func Load(path string) (Settings, error) {
	s := Defaults()
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return s, nil
	}
	if err != nil {
		return s, err
	}
	if err := json.Unmarshal(data, &s); err != nil {
		return Defaults(), fmt.Errorf("设置文件已损坏，已使用默认设置（%s）：%w", path, err)
	}
	s.Normalize()
	return s, nil
}

// Save writes settings atomically, so a crash never leaves a partial file.
func Save(path string, s Settings) error {
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	return WriteFileAtomic(path, data)
}

// WriteFileAtomic writes data to a temporary file and renames it over path.
func WriteFileAtomic(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".*.tmp")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// NewAPIKey returns a random key in the usual "sk-" form expected by
// OpenAI-compatible clients.
func NewAPIKey() string {
	b := make([]byte, 24)
	if _, err := rand.Read(b); err != nil {
		panic(err) // crypto/rand never fails on supported platforms
	}
	return "sk-" + base64.RawURLEncoding.EncodeToString(b)
}

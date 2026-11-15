package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadMissingReturnsDefaults(t *testing.T) {
	s, err := Load(filepath.Join(t.TempDir(), "settings.json"))
	if err != nil || s != Defaults() {
		t.Fatalf("got %+v, %v", s, err)
	}
}

func TestSaveLoadRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "data", "settings.json")
	want := Defaults()
	want.Model, want.VRAMGiB, want.Port = "hy-mt2-1.8b", 6.5, 19000
	if err := Save(path, want); err != nil {
		t.Fatal(err)
	}
	got, err := Load(path)
	if err != nil || got != want {
		t.Fatalf("got %+v, %v", got, err)
	}
	entries, _ := os.ReadDir(filepath.Dir(path))
	if len(entries) != 1 {
		t.Errorf("temporary files left behind: %v", entries)
	}
}

func TestNormalize(t *testing.T) {
	s := Settings{Port: 80, VRAMGiB: -1, ContextLen: 10, MaxSeqs: 5000, Mirror: "bogus", LAN: true}
	s.Normalize()
	if s.Port != 18080 || s.VRAMGiB != 0 || s.ContextLen != 0 || s.MaxSeqs != 0 || s.Mirror != "auto" {
		t.Errorf("not normalized: %+v", s)
	}
	if !strings.HasPrefix(s.APIKey, "sk-") || len(s.APIKey) < 30 {
		t.Errorf("LAN access must generate an API key, got %q", s.APIKey)
	}
}

func TestCorruptFileIsReported(t *testing.T) {
	path := filepath.Join(t.TempDir(), "settings.json")
	os.WriteFile(path, []byte("{not json"), 0o644)
	s, err := Load(path)
	if err == nil || s != Defaults() {
		t.Fatalf("got %+v, %v", s, err)
	}
}

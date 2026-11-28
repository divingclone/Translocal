package models

import (
	"strings"
	"testing"
)

func lang(t *testing.T, code string) Language {
	t.Helper()
	l, ok := LookupLanguage(code)
	if !ok {
		t.Fatalf("unknown language %q", code)
	}
	return l
}

func TestRegistryIsConsistent(t *testing.T) {
	ids := map[string]bool{}
	for _, m := range All() {
		if ids[m.ID] {
			t.Errorf("duplicate model id %q", m.ID)
		}
		ids[m.ID] = true
		if m.Family == nil || m.ContextLen <= 0 || len(m.Variants) == 0 || !strings.HasPrefix(m.Homepage, "https://") {
			t.Errorf("%s: incomplete declaration", m.ID)
		}
		seenCodes := map[string]bool{}
		seenNames := map[string]bool{}
		for _, code := range m.Family.Languages {
			l, ok := LookupLanguage(code)
			if !ok || code == "" {
				t.Errorf("%s: unknown language code %q", m.ID, code)
				continue
			}
			if seenCodes[code] {
				t.Errorf("%s: duplicate language code %q", m.ID, code)
			}
			seenCodes[code] = true
			if seenNames[l.Name] {
				t.Errorf("%s: duplicate language name %q", m.ID, l.Name)
			}
			seenNames[l.Name] = true
		}
		prev := 1 << 30
		for _, v := range m.Variants {
			if len(v.Revision) != 40 || v.Repo == "" || v.ID == "" {
				t.Errorf("%s/%s: repo and a pinned 40-character revision are required", m.ID, v.ID)
			}
			if v.MinVRAMGiB <= 0 || v.RecommendedVRAMGiB < v.MinVRAMGiB {
				t.Errorf("%s/%s: invalid VRAM requirements", m.ID, v.ID)
			}
			if v.MinSM > prev {
				t.Errorf("%s: variants must be ordered from most to least demanding", m.ID)
			}
			prev = v.MinSM
		}
	}
}

func TestVariantFor(t *testing.T) {
	for _, id := range []string{"hy-mt3-1.8b", "hy-mt2-1.8b"} {
		m, ok := Lookup(id)
		if !ok {
			t.Fatalf("missing %s", id)
		}
		for sm, want := range map[int]string{120: "nvfp4", 121: "nvfp4", 89: "int4", 86: "int4", 80: "int4"} {
			v, ok := m.VariantFor(sm)
			if !ok || v.ID != want {
				t.Errorf("%s sm %d: got %v, want %s", id, sm, v, want)
			}
		}
		if _, ok := m.VariantFor(75); ok {
			t.Errorf("%s: RTX 20 (sm 75) must not be supported", id)
		}
	}
}

func TestHyMT3(t *testing.T) {
	f := hyMT3
	if got := len(f.Languages); got != 102 {
		t.Fatalf("Hy-MT3 languages = %d, want 102", got)
	}
	if got := f.Prompt("今天天气很好", Auto, lang(t, "nb")); !strings.HasPrefix(got, "将以下文本翻译为挪威语，") {
		t.Errorf("nb zh prompt = %q", got)
	}
	if got := f.Prompt("Hello", lang(t, "en"), lang(t, "nb")); !strings.HasPrefix(got, "Translate the following text into Norwegian.") {
		t.Errorf("nb en prompt = %q", got)
	}
	if got := f.Prompt("今天天气很好", Auto, lang(t, "kk-Arab")); !strings.HasPrefix(got, "将以下文本翻译为阿拉伯字母哈萨克语，") {
		t.Errorf("kk-Arab prompt = %q", got)
	}
	if got := f.Prompt("今天天气很好", Auto, lang(t, "kk-Cyrl")); !strings.HasPrefix(got, "将以下文本翻译为西里尔哈萨克语，") {
		t.Errorf("kk-Cyrl prompt = %q", got)
	}
	if got := f.Prompt("Hello", lang(t, "en"), lang(t, "mn-Mong")); !strings.HasPrefix(got, "Translate the following text into Traditional Mongolian.") {
		t.Errorf("mn-Mong prompt = %q", got)
	}
	if got := f.Prompt("Hello", lang(t, "en"), lang(t, "mn-Cyrl")); !strings.HasPrefix(got, "Translate the following text into Cyrillic Mongolian.") {
		t.Errorf("mn-Cyrl prompt = %q", got)
	}
}

func TestHyMT2Prompts(t *testing.T) {
	f := hyMT2
	got := f.Prompt("Hello", lang(t, "en"), lang(t, "zh"))
	want := "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nHello"
	if got != want {
		t.Errorf("zh prompt:\n got %q\nwant %q", got, want)
	}
	got = f.Prompt("Bonjour", lang(t, "fr"), lang(t, "de"))
	want = "Translate the following text into German. Note that you should only output the translated result without any additional explanation:\n\nBonjour"
	if got != want {
		t.Errorf("en prompt:\n got %q\nwant %q", got, want)
	}
	// Auto-detected Chinese source picks the Chinese prompt with Chinese names.
	if got := f.Prompt("今天天气很好", Auto, lang(t, "en")); !strings.HasPrefix(got, "将以下文本翻译为英语") {
		t.Errorf("auto Chinese source: %q", got)
	}
	// Japanese text also contains Han characters but must not count as Chinese.
	if got := f.Prompt("今日はいい天気です", Auto, lang(t, "en")); !strings.HasPrefix(got, "Translate the following text into English.") {
		t.Errorf("auto Japanese source: %q", got)
	}
}

func TestIndexTranslatePrompts(t *testing.T) {
	f := indexTranslate
	got := f.Prompt("  你好，世界。\n", Auto, lang(t, "en"))
	want := "请将以下文本翻译为英语，直接输出翻译结果，不要进行任何解释。\n\n你好，世界。"
	if got != want {
		t.Errorf("auto source:\n got %q\nwant %q", got, want)
	}
	got = f.Prompt("Hello", lang(t, "en"), lang(t, "ja"))
	want = "请将以下英语文本翻译为日语，直接输出翻译结果，不要进行任何解释。\n\nHello"
	if got != want {
		t.Errorf("explicit source:\n got %q\nwant %q", got, want)
	}
	if f.ChatTemplateKwargs["enable_thinking"] != false {
		t.Error("thinking must be disabled for Index-Translate")
	}
}

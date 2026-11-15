package models

// Language is a translation language. Prompts use the full names: Chinese
// prompts take Name, English prompts take English.
type Language struct {
	Code    string // stable identifier used in settings, e.g. "zh-Hant"
	Name    string // Chinese name, shown in the UI and used in Chinese prompts
	English string // English name, used in English prompts
}

// Auto is the "detect the source language" choice. It is not a real
// language and is never a valid target.
var Auto = Language{Code: "", Name: "自动检测", English: "Auto"}

// languages lists every language known to Translocal. Each family declares
// which of these codes it supports.
var languages = []Language{
	{"zh", "中文", "Chinese"},
	{"en", "英语", "English"},
	{"ja", "日语", "Japanese"},
	{"ko", "韩语", "Korean"},
	{"zh-Hant", "繁体中文", "Traditional Chinese"},
	{"yue", "粤语", "Cantonese"},
	{"fr", "法语", "French"},
	{"de", "德语", "German"},
	{"es", "西班牙语", "Spanish"},
	{"pt", "葡萄牙语", "Portuguese"},
	{"it", "意大利语", "Italian"},
	{"ru", "俄语", "Russian"},
	{"ar", "阿拉伯语", "Arabic"},
	{"tr", "土耳其语", "Turkish"},
	{"th", "泰语", "Thai"},
	{"vi", "越南语", "Vietnamese"},
	{"ms", "马来语", "Malay"},
	{"id", "印尼语", "Indonesian"},
	{"fil", "菲律宾语", "Filipino"},
	{"hi", "印地语", "Hindi"},
	{"pl", "波兰语", "Polish"},
	{"cs", "捷克语", "Czech"},
	{"nl", "荷兰语", "Dutch"},
	{"uk", "乌克兰语", "Ukrainian"},
	{"fa", "波斯语", "Persian"},
	{"he", "希伯来语", "Hebrew"},
	{"km", "高棉语", "Khmer"},
	{"my", "缅甸语", "Burmese"},
	{"gu", "古吉拉特语", "Gujarati"},
	{"ur", "乌尔都语", "Urdu"},
	{"te", "泰卢固语", "Telugu"},
	{"mr", "马拉地语", "Marathi"},
	{"bn", "孟加拉语", "Bengali"},
	{"ta", "泰米尔语", "Tamil"},
	{"bo", "藏语", "Tibetan"},
	{"kk", "哈萨克语", "Kazakh"},
	{"mn", "蒙古语", "Mongolian"},
	{"ug", "维吾尔语", "Uyghur"},
	{"ro", "罗马尼亚语", "Romanian"},
	{"sv", "瑞典语", "Swedish"},
	{"el", "希腊语", "Greek"},
	{"da", "丹麦语", "Danish"},
	{"hu", "匈牙利语", "Hungarian"},
	{"fi", "芬兰语", "Finnish"},
	{"nb", "书面挪威语", "Norwegian Bokmål"},
	{"sk", "斯洛伐克语", "Slovak"},
	{"bg", "保加利亚语", "Bulgarian"},
}

// LookupLanguage returns the language with the given code. The empty code
// is Auto.
func LookupLanguage(code string) (Language, bool) {
	if code == "" {
		return Auto, true
	}
	for _, l := range languages {
		if l.Code == code {
			return l, true
		}
	}
	return Language{}, false
}

// isChinese reports whether l is a Chinese variety, for which Chinese
// prompts are the natural choice.
func isChinese(l Language) bool {
	return l.Code == "zh" || l.Code == "zh-Hant" || l.Code == "yue"
}

// looksChinese guesses whether text is Chinese: it has Han characters but no
// kana or hangul, which would point to Japanese or Korean.
func looksChinese(text string) bool {
	han := false
	for _, r := range text {
		switch {
		case r >= 0x3040 && r <= 0x30FF, r >= 0xAC00 && r <= 0xD7AF, r >= 0x1100 && r <= 0x11FF:
			return false
		case r >= 0x4E00 && r <= 0x9FFF, r >= 0x3400 && r <= 0x4DBF:
			han = true
		}
	}
	return han
}

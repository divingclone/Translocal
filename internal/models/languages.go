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
	{"kk-Arab", "阿拉伯字母哈萨克语", "Arabic Kazakh"},
	{"kk-Cyrl", "西里尔哈萨克语", "Cyrillic Kazakh"},
	{"mn", "蒙古语", "Mongolian"},
	{"mn-Mong", "传统蒙古语", "Traditional Mongolian"},
	{"mn-Cyrl", "西里尔蒙古语", "Cyrillic Mongolian"},
	{"ug", "维吾尔语", "Uyghur"},
	{"ro", "罗马尼亚语", "Romanian"},
	{"sv", "瑞典语", "Swedish"},
	{"el", "希腊语", "Greek"},
	{"da", "丹麦语", "Danish"},
	{"hu", "匈牙利语", "Hungarian"},
	{"fi", "芬兰语", "Finnish"},
	{"nb", "书面挪威语", "Norwegian Bokmål"},
	{"nn", "新挪威语", "Norwegian Nynorsk"},
	{"sk", "斯洛伐克语", "Slovak"},
	{"bg", "保加利亚语", "Bulgarian"},
	{"sr", "塞尔维亚语", "Serbian"},
	{"hr", "克罗地亚语", "Croatian"},
	{"sl", "斯洛文尼亚语", "Slovenian"},
	{"sq", "阿尔巴尼亚语", "Albanian"},
	{"mk", "马其顿语", "Macedonian"},
	{"be", "白俄罗斯语", "Belarusian"},
	{"lt", "立陶宛语", "Lithuanian"},
	{"lv", "拉脱维亚语", "Latvian"},
	{"et", "爱沙尼亚语", "Estonian"},
	{"is", "冰岛语", "Icelandic"},
	{"ga", "爱尔兰语", "Irish"},
	{"gd", "苏格兰盖尔语", "Scottish Gaelic"},
	{"cy", "威尔士语", "Welsh"},
	{"ca", "加泰罗尼亚语", "Catalan"},
	{"gl", "加利西亚语", "Galician"},
	{"eu", "巴斯克语", "Basque"},
	{"af", "南非荷兰语", "Afrikaans"},
	{"lb", "卢森堡语", "Luxembourgish"},
	{"mt", "马耳他语", "Maltese"},
	{"eo", "世界语", "Esperanto"},
	{"yi", "意第绪语", "Yiddish"},
	{"hy", "亚美尼亚语", "Armenian"},
	{"ka", "格鲁吉亚语", "Georgian"},
	{"az", "阿塞拜疆语", "Azerbaijani"},
	{"uz", "乌兹别克语", "Uzbek"},
	{"ky", "吉尔吉斯语", "Kyrgyz"},
	{"tk", "土库曼语", "Turkmen"},
	{"tg", "塔吉克语", "Tajik"},
	{"tt", "鞑靼语", "Tatar"},
	{"ba", "巴什基尔语", "Bashkir"},
	{"ku", "库尔德语", "Kurdish"},
	{"ckb", "中库尔德语", "Central Kurdish"},
	{"ps", "普什图语", "Pashto"},
	{"ne", "尼泊尔语", "Nepali"},
	{"si", "僧伽罗语", "Sinhala"},
	{"pa", "旁遮普语", "Punjabi"},
	{"sd", "信德语", "Sindhi"},
	{"as", "阿萨姆语", "Assamese"},
	{"or", "奥里亚语", "Odia"},
	{"kn", "卡纳达语", "Kannada"},
	{"ml", "马拉雅拉姆语", "Malayalam"},
	{"sa", "梵语", "Sanskrit"},
	{"lo", "老挝语", "Lao"},
	{"jv", "爪哇语", "Javanese"},
	{"su", "巽他语", "Sundanese"},
	{"ceb", "宿务语", "Cebuano"},
	{"war", "瓦瑞语", "Waray"},
	{"sw", "斯瓦希里语", "Swahili"},
	{"am", "阿姆哈拉语", "Amharic"},
	{"so", "索马里语", "Somali"},
	{"mg", "马达加斯加语", "Malagasy"},
	{"ht", "海地克里奥尔语", "Haitian Creole"},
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

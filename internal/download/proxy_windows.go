package download

import (
	"net/http"
	"net/url"
	"strings"
	"syscall"
	"unsafe"
)

// systemProxy returns the proxy configured in Windows Internet settings,
// which tools such as v2rayN or Clash set; Go itself only reads
// environment variables.
func systemProxy() *url.URL {
	var key syscall.Handle
	path, _ := syscall.UTF16PtrFromString(`Software\Microsoft\Windows\CurrentVersion\Internet Settings`)
	if syscall.RegOpenKeyEx(syscall.HKEY_CURRENT_USER, path, 0, syscall.KEY_READ, &key) != nil {
		return nil
	}
	defer syscall.RegCloseKey(key)
	var enabled uint32
	size := uint32(4)
	name, _ := syscall.UTF16PtrFromString("ProxyEnable")
	if syscall.RegQueryValueEx(key, name, nil, nil, (*byte)(unsafe.Pointer(&enabled)), &size) != nil || enabled == 0 {
		return nil
	}
	buf := make([]uint16, 1024)
	size = uint32(len(buf) * 2)
	name, _ = syscall.UTF16PtrFromString("ProxyServer")
	if syscall.RegQueryValueEx(key, name, nil, nil, (*byte)(unsafe.Pointer(&buf[0])), &size) != nil {
		return nil
	}
	return parseProxyServer(syscall.UTF16ToString(buf))
}

// parseProxyServer reads "host:port" or "http=h:p;https=h:p;socks=h:p".
func parseProxyServer(s string) *url.URL {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	if !strings.Contains(s, "=") {
		return proxyURL("http", s)
	}
	entries := map[string]string{}
	for _, part := range strings.Split(s, ";") {
		if k, v, ok := strings.Cut(part, "="); ok {
			entries[strings.ToLower(strings.TrimSpace(k))] = strings.TrimSpace(v)
		}
	}
	if v := entries["https"]; v != "" {
		return proxyURL("http", v)
	}
	if v := entries["http"]; v != "" {
		return proxyURL("http", v)
	}
	if v := entries["socks"]; v != "" {
		return proxyURL("socks5", v)
	}
	return nil
}

func proxyURL(scheme, hostport string) *url.URL {
	if strings.Contains(hostport, "://") {
		u, err := url.Parse(hostport)
		if err != nil {
			return nil
		}
		return u
	}
	return &url.URL{Scheme: scheme, Host: hostport}
}

// proxy uses proxy environment variables when set, else the system proxy.
func proxy(req *http.Request) (*url.URL, error) {
	if u, err := http.ProxyFromEnvironment(req); u != nil || err != nil {
		return u, err
	}
	return systemProxy(), nil
}

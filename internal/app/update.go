package app

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

const (
	// RepoURL is the project's public GitHub repository.
	RepoURL     = "https://github.com/divingclone/Translocal"
	ReleasesURL = RepoURL + "/releases"
	IssuesURL   = RepoURL + "/issues"

	latestReleaseAPI = "https://api.github.com/repos/divingclone/Translocal/releases/latest"
)

// UpdateInfo describes a published GitHub release.
type UpdateInfo struct {
	Version string // normalized version without leading "v", e.g. "0.2.0"
	Tag     string // GitHub release tag, e.g. "v0.2.0"
	URL     string // GitHub release page URL
}

// UpdateStatus reports the state of update checks for the UI.
type UpdateStatus struct {
	Checking  bool
	Checked   bool
	Available bool
	Current   string
	Latest    UpdateInfo
	Error     string // populated only for manual checks; startup checks fail silently
}

// UpdateStatus returns the latest update check state.
func (a *App) UpdateStatus() UpdateStatus {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.update
}

// TakeUpdateNotice returns a newly discovered update once so the window can
// notify the user without repeating the toast on later redraws.
func (a *App) TakeUpdateNotice() (UpdateInfo, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.updateNotice || !a.update.Available {
		return UpdateInfo{}, false
	}
	a.updateNotice = false
	return a.update.Latest, true
}

// CheckUpdate checks GitHub Releases in the background for a newer version.
// Startup checks (manual=false) fail silently so offline users are never
// interrupted; manual checks report errors in UpdateStatus.Error.
func (a *App) CheckUpdate(currentVersion string, manual bool) {
	current := normalizeVersion(currentVersion)
	a.mu.Lock()
	if a.update.Checking {
		a.mu.Unlock()
		return
	}
	a.update.Checking = true
	a.update.Current = current
	if manual {
		a.update.Error = ""
	}
	apiURL := a.updateAPIURL
	if apiURL == "" {
		apiURL = latestReleaseAPI
	}
	client := a.download
	quit := a.quit
	a.mu.Unlock()
	a.onChange()

	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		go func() {
			select {
			case <-quit:
				cancel()
			case <-ctx.Done():
			}
		}()

		info, noRelease, err := fetchLatestRelease(ctx, client, apiURL, current)

		a.mu.Lock()
		a.update.Checking = false
		if err != nil {
			if manual {
				if noRelease {
					a.update.Error = "尚未发布正式版本。"
				} else {
					a.update.Error = "检查更新失败：无法连接 GitHub。"
				}
			}
			a.mu.Unlock()
			a.onChange()
			return
		}
		a.update.Checked = true
		a.update.Error = ""
		newer := current != "" && compareVersions(info.Version, current) > 0
		a.update.Available = newer
		a.update.Latest = info
		if newer && (!a.updateNotified || a.updateNotifiedTag != info.Tag) {
			a.updateNotice = true
			a.updateNotified = true
			a.updateNotifiedTag = info.Tag
		}
		a.mu.Unlock()
		a.onChange()
	}()
}

func fetchLatestRelease(ctx context.Context, client *http.Client, apiURL, current string) (info UpdateInfo, noRelease bool, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, apiURL, nil)
	if err != nil {
		return UpdateInfo{}, false, err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	ua := "Translocal"
	if current != "" {
		ua += "/" + current
	}
	req.Header.Set("User-Agent", ua)
	resp, err := client.Do(req)
	if err != nil {
		return UpdateInfo{}, false, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return UpdateInfo{}, true, fmt.Errorf("no releases")
	}
	if resp.StatusCode != http.StatusOK {
		return UpdateInfo{}, false, fmt.Errorf("github status %d", resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return UpdateInfo{}, false, err
	}
	var rel struct {
		TagName    string `json:"tag_name"`
		HTMLURL    string `json:"html_url"`
		Draft      bool   `json:"draft"`
		Prerelease bool   `json:"prerelease"`
	}
	if err := json.Unmarshal(body, &rel); err != nil {
		return UpdateInfo{}, false, err
	}
	if rel.Draft || rel.Prerelease {
		return UpdateInfo{}, true, fmt.Errorf("no stable release")
	}
	ver := normalizeVersion(rel.TagName)
	if ver == "" {
		return UpdateInfo{}, false, fmt.Errorf("empty tag_name")
	}
	return UpdateInfo{
		Version: ver,
		Tag:     strings.TrimSpace(rel.TagName),
		URL:     safeReleaseURL(rel.HTMLURL),
	}, false, nil
}

func safeReleaseURL(raw string) string {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || u.Scheme != "https" || !strings.EqualFold(u.Host, "github.com") {
		return ReleasesURL
	}
	return u.String()
}

func normalizeVersion(v string) string {
	v = strings.TrimSpace(v)
	v = strings.TrimPrefix(v, "v")
	v = strings.TrimPrefix(v, "V")
	return v
}

// compareVersions compares two dot-separated version strings (e.g. "0.10.0" vs
// "0.2.0"). Pre-release suffixes sort below their matching release ("0.2.0-rc1"
// < "0.2.0"). Returns -1, 0 or 1.
func compareVersions(a, b string) int {
	aCore, aPre := splitVersion(normalizeVersion(a))
	bCore, bPre := splitVersion(normalizeVersion(b))
	aParts, aOK := parseVersionParts(aCore)
	bParts, bOK := parseVersionParts(bCore)
	if !aOK || !bOK {
		return 0
	}
	n := max(len(aParts), len(bParts))
	for i := 0; i < n; i++ {
		var x, y int
		if i < len(aParts) {
			x = aParts[i]
		}
		if i < len(bParts) {
			y = bParts[i]
		}
		if x < y {
			return -1
		}
		if x > y {
			return 1
		}
	}
	switch {
	case aPre == "" && bPre != "":
		return 1
	case aPre != "" && bPre == "":
		return -1
	default:
		return strings.Compare(aPre, bPre)
	}
}

func splitVersion(v string) (core, pre string) {
	if i := strings.IndexByte(v, '+'); i >= 0 {
		v = v[:i]
	}
	if i := strings.IndexByte(v, '-'); i >= 0 {
		return v[:i], v[i+1:]
	}
	return v, ""
}

func parseVersionParts(core string) ([]int, bool) {
	if core == "" {
		return nil, false
	}
	segs := strings.Split(core, ".")
	parts := make([]int, len(segs))
	for i, s := range segs {
		n, err := strconv.Atoi(s)
		if err != nil || n < 0 {
			return nil, false
		}
		parts[i] = n
	}
	return parts, true
}

// Command icon writes assets/icon.png, the app icon MyGo builds into
// Translocal.exe, from the drawing the tray icon also uses.
//
//	go run ./tools/icon
package main

import (
	"log"
	"os"

	"translocal/internal/gui"
)

func main() {
	if err := os.MkdirAll("assets", 0o755); err != nil {
		log.Fatal(err)
	}
	if err := os.WriteFile("assets/icon.png", gui.Icon(1024), 0o644); err != nil {
		log.Fatal(err)
	}
}

package gui

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
)

// Icon draws the app icon at size×size pixels: two speech bubbles, one
// behind the other, on a rounded square shaded from blue to violet. The
// same drawing makes the tray icon and assets/icon.png (tools/icon).
func Icon(size int) []byte {
	img := image.NewNRGBA(image.Rect(0, 0, size, size))
	const ss = 4 // supersampling per axis, for smooth edges
	s := float64(size)
	for y := 0; y < size; y++ {
		for x := 0; x < size; x++ {
			var r, g, b, a float64
			for sy := 0; sy < ss; sy++ {
				for sx := 0; sx < ss; sx++ {
					px := (float64(x) + (float64(sx)+0.5)/ss) / s
					py := (float64(y) + (float64(sy)+0.5)/ss) / s
					cr, cg, cb, ca := shade(px, py)
					r, g, b, a = r+cr*ca, g+cg*ca, b+cb*ca, a+ca
				}
			}
			n := float64(ss * ss)
			if a == 0 {
				continue
			}
			img.SetNRGBA(x, y, color.NRGBA{R: u8(r / a), G: u8(g / a), B: u8(b / a), A: u8(a / n)})
		}
	}
	var buf bytes.Buffer
	png.Encode(&buf, img)
	return buf.Bytes()
}

// shade returns the color and opacity at a point of the unit square.
func shade(x, y float64) (r, g, b, a float64) {
	if !inRoundRect(x, y, 0.02, 0.02, 0.98, 0.98, 0.22) {
		return 0, 0, 0, 0
	}
	t := (x + y) / 2 // diagonal gradient #2563EB → #7C3AED
	r, g, b, a = lerp(0x25, 0x7C, t)/255, lerp(0x63, 0x3A, t)/255, lerp(0xEB, 0xED, t)/255, 1
	// The bubble behind, upper left, half see-through.
	if inRoundRect(x, y, 0.17, 0.20, 0.63, 0.53, 0.10) || inTriangle(x, y, 0.25, 0.50, 0.36, 0.50, 0.22, 0.64) {
		r, g, b = mix(r, 1, 0.55), mix(g, 1, 0.55), mix(b, 1, 0.55)
	}
	// The bubble in front, lower right, with its tail on the right.
	if inRoundRect(x, y, 0.37, 0.43, 0.83, 0.76, 0.10) || inTriangle(x, y, 0.64, 0.73, 0.75, 0.73, 0.78, 0.86) {
		r, g, b = 1, 1, 1
	}
	return r, g, b, a
}

func inRoundRect(x, y, x0, y0, x1, y1, radius float64) bool {
	cx := math.Max(x0+radius, math.Min(x, x1-radius))
	cy := math.Max(y0+radius, math.Min(y, y1-radius))
	return x >= x0 && x <= x1 && y >= y0 && y <= y1 && math.Hypot(x-cx, y-cy) <= radius
}

func inTriangle(x, y, ax, ay, bx, by, cx, cy float64) bool {
	d1 := (x-bx)*(ay-by) - (ax-bx)*(y-by)
	d2 := (x-cx)*(by-cy) - (bx-cx)*(y-cy)
	d3 := (x-ax)*(cy-ay) - (cx-ax)*(y-ay)
	neg := d1 < 0 || d2 < 0 || d3 < 0
	pos := d1 > 0 || d2 > 0 || d3 > 0
	return !(neg && pos)
}

func lerp(a, b, t float64) float64 { return a + (b-a)*t }
func mix(a, b, t float64) float64  { return a + (b-a)*t }
func u8(v float64) uint8           { return uint8(math.Round(math.Max(0, math.Min(1, v)) * 255)) }

//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITR3DInnerForConstIters(t *testing.T) {
	b, err := os.ReadFile(`../bench/compare/testdata/game/mandelbrot.lua`)
	if err != nil {
		t.Fatal(err)
	}
	p, err := compiler.Compile("mb", string(b))
	if err != nil {
		t.Fatal(err)
	}
	fb := &ir.Feedback{
		EnableSIMD: true,
		ArrKinds:   map[uint8]uint8{8: ir.ArrKindInt},
	}
	regs := ir.OptimizeProto(p, fb, 6, 12, 32)
	found := false
	for entry, r := range regs {
		if r.HasInnerWhile {
			found = true
			if r.InnerWhileConstIters != 49 {
				t.Fatalf("entry=%d innerWhileHead=%d: got InnerWhileConstIters=%d, want 49",
					entry, r.InnerWhileHeadBlk, r.InnerWhileConstIters)
			}
		}
	}
	if !found {
		t.Fatalf("expected inner-while region in game/mandelbrot, got %d regions", len(regs))
	}
}

func TestJITR3DParityPUC55(t *testing.T) {
	lua55 := `D:\moeluajitlab\work35\lua55.exe`
	if _, err := os.Stat(lua55); err != nil {
		t.Skipf("PUC Lua 5.5.1 not found at %s", lua55)
	}
	cases := []struct {
		name string
		code string
	}{
		{
			name: "mandelbrot_200_checksum",
			code: `
local N = 200
local M, ba, bb, buf = 2/N, 2^(N%8+1)-1, 2^(8-N%8), {}
local sum = 0
for y=0,N-1 do
  local Ci, b, p = y*M-1, 1, 0
  for x=0,N-1 do
    local Cr = x*M-1.5
    local Zr, Zi, Zrq, Ziq = Cr, Ci, Cr*Cr, Ci*Ci
    b = b + b
    for i=1,49 do
      Zi = Zr*Zi*2 + Ci
      Zr = Zrq-Ziq + Cr
      Ziq = Zi*Zi
      Zrq = Zr*Zr
      if Zrq+Ziq > 4.0 then b = b + 1; break; end
    end
    if b >= 256 then p = p + 1; buf[p] = 511 - b; b = 1; end
  end
  if b ~= 1 then p = p + 1; buf[p] = (ba-b)*bb; end
  for k=1,p do sum = sum + buf[k] * k end
end
return tostring(sum)`,
		},
		{
			name: "fp_sign_zero_nan_inf",
			code: `
local function sgn(x)
  if x ~= x then return "nan" end
  if x == 0 then return (1/x < 0) and "-0.0" or "+0.0" end
  return tostring(x)
end
local out = {}
for i = 1, 100 do
  local a = -0.0
  local b = a
  if i % 2 == 0 then b = -b end
  local c = b * 1.0
  local d = (0.0/0.0)
  local e = 1.0/0.0
  local f = (-1.0/0.0) % 3.0
  local g = (-0.0) % 3.0
  local h = (-6.0) % 3.0
  local j = (2.5)^(-1)
  local k = (-0.0)^(0.5)
  out[i] = table.concat({sgn(a), sgn(b), sgn(c), sgn(d), sgn(e), sgn(f), sgn(g), sgn(h), sgn(j), sgn(k)}, ",")
end
return table.concat({out[1], out[2], out[99], out[100]}, "|")`,
		},
		{
			name: "inner_for_break_and_limit",
			code: `
local tot = 0
for x = 1, 500 do
  local acc = 0
  for i = 1, 49 do
    acc = acc + i
    if acc > x then break end
  end
  tot = tot + acc
end
return tostring(tot)`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cmd := exec.Command(lua55, "-e", "print((function() "+tc.code+" end)())")
			wantBytes, err := cmd.Output()
			if err != nil {
				t.Fatalf("lua55 failed: %v", err)
			}
			want := strings.TrimSpace(string(wantBytes))

			s, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString|LibIO, false, 0, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			s.SetJITEnabled(true)
			cl, err := s.loadChunkString(tc.code, "="+tc.name, "t", NilValue(), false, false, false)
			if err != nil {
				t.Fatal(err)
			}
			res, err := s.Call(cl)
			if err != nil {
				t.Fatal(err)
			}
			got := ""
			if len(res) > 0 {
				got = s.StringData(s.asString(res[0]))
			}
			if got != want {
				t.Fatalf("parity mismatch:\n got: %q\nwant: %q", got, want)
			}
		})
	}
}

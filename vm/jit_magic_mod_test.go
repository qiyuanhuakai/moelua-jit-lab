package vm

import (
	"math"
	"math/big"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestMagicSignedDivPosExact(t *testing.T) {
	divs := []int64{3, 5, 6, 7, 9, 10, 11, 12, 13, 17, 31, 60, 99, 100, 251, 139968, 1000000007, 1<<31 - 1, 1 << 40, math.MaxInt64/2 + 1, math.MaxInt64 - 1, math.MaxInt64}
	xs := []int64{
		math.MinInt64, math.MinInt64 + 1, math.MinInt64 + 2, math.MinInt64 + 139967, math.MinInt64 + 139968,
		-1e15 - 3, -1e9 - 7, -139969, -139968, -139967, -100, -13, -7, -3, -2, -1,
		0, 1, 2, 3, 7, 13, 100, 139967, 139968, 139969, 1e9 + 7, 1e15 + 3,
		math.MaxInt64 - 139968, math.MaxInt64 - 139967, math.MaxInt64 - 2, math.MaxInt64 - 1, math.MaxInt64,
	}
	for _, d := range divs {
		if d < 3 || (d&(d-1)) == 0 {
			continue
		}
		m, addD, sh := ir.MagicSignedDivPos(d)
		bm := big.NewInt(m)
		for _, x := range xs {
			// Compute signed high 64 bits of x * m exactly.
			prod := new(big.Int).Mul(big.NewInt(x), bm)
			hi := new(big.Int).Rsh(prod, 64).Int64()
			if addD {
				hi += x
			}
			if sh > 0 {
				hi >>= sh
			}
			q := hi + int64(uint64(x)>>63)
			wantQ := x / d
			if q != wantQ {
				t.Fatalf("d=%d x=%d (m=%d addD=%v sh=%d): got q=%d want %d", d, x, m, addD, sh, q, wantQ)
			}
			rem := x - q*d
			if rem < 0 {
				rem += d
			}
			wantRem := x % d
			if wantRem < 0 {
				wantRem += d
			}
			if rem != wantRem {
				t.Fatalf("d=%d x=%d: got rem=%d want %d", d, x, rem, wantRem)
			}
		}
	}
}

func TestJITMagicModKParity(t *testing.T) {
	src := `
local function runMod(n, seed)
  local s = 0
  local y = seed
  for i = 1, n do
    y = (y * 3877 + 29573) % 139968
    s = s + (y % 3) + (y % 7) + (y % 10) + ((y - 70000) % 13) + ((-i) % 5)
  end
  return y, s
end
local function runExtreme()
  local vals = {
    math.mininteger, math.mininteger + 1, -139969, -139968, -139967,
    -1, 0, 1, 139967, 139968, 139969, math.maxinteger - 1, math.maxinteger,
  }
  local s = 0
  for r = 1, 20 do
    for i = 1, #vals do
      local v = vals[i]
      s = s ~ (v % 3) ~ (v % 7) ~ (v % 139968) ~ (v % 1000000007) ~ (v % math.maxinteger)
    end
  end
  return s
end
local y1, s1 = runMod(5000, 42)
local y2, s2 = runMod(500, -123456)
local e = runExtreme()
return string.format("%d,%d|%d,%d|%d", y1, s1, y2, s2, e)
`
	sJIT, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sJIT.Close()
	sJIT.SetJITEnabled(true)
	clJIT, err := sJIT.loadChunkString(src, "=magic_mod", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	resJIT, err := sJIT.Call(clJIT)
	if err != nil {
		t.Fatal(err)
	}
	gotJIT := sJIT.FormatValue(resJIT[0])

	sInterp, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sInterp.Close()
	sInterp.SetJITEnabled(false)
	clInterp, err := sInterp.loadChunkString(src, "=magic_mod", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	resInterp, err := sInterp.Call(clInterp)
	if err != nil {
		t.Fatal(err)
	}
	gotInterp := sInterp.FormatValue(resInterp[0])

	if gotJIT != gotInterp {
		t.Fatalf("JIT/interp mismatch:\n  JIT:    %s\n  interp: %s", gotJIT, gotInterp)
	}
	luaPath := `D:\moeluajitlab\work35\lua55.exe`
	if _, err := os.Stat(luaPath); err == nil {
		tmp := filepath.Join(t.TempDir(), "t.lua")
		if err := os.WriteFile(tmp, []byte("print((function()\n"+src+"\nend)())\n"), 0644); err != nil {
			t.Fatal(err)
		}
		out, err := exec.Command(luaPath, tmp).Output()
		if err != nil {
			t.Fatalf("lua55 failed: %v", err)
		}
		want := strings.TrimSpace(string(out))
		if gotJIT != want {
			t.Fatalf("JIT/PUC5.5.1 mismatch:\n  JIT:  %s\n  PUC:  %s", gotJIT, want)
		}
		t.Logf("PUC5.5.1 parity PASS: %s", gotJIT)
	}
}

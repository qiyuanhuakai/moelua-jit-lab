package vm

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITInnerForUnroll2Parity(t *testing.T) {
	src := `
local function A(i, j)
  local ij = i + j - 1
  return 1.0 / (ij * (ij - 1) * 0.5 + i)
end

-- 1. DivF reduction with acc on left (spectralnorm Av shape), lengths 0..7, 100, 101.
local function divSumLeft(x, y, lo, hi)
  for i = lo, hi do
    local a = 0.0
    for j = lo, hi do
      a = a + x[j] * A(i, j)
    end
    y[i] = a
  end
end

-- 2. DivF reduction with acc on right (strict IEEE-754 operand order).
local function divSumRight(x, y, N)
  for i = 1, N do
    local a = 0.0
    for j = 1, N do
      a = x[j] * A(i, j) + a
    end
    y[i] = a
  end
end

-- 3. SqrtF reduction with negative/subnormal/large inputs.
local sqrt = math.sqrt
local function sqrtSum(x, y, N)
  for i = 1, N do
    local a = 0.0
    for j = 1, N do
      a = a + x[j] / sqrt(i + j + 0.25)
    end
    y[i] = a
  end
end

-- 4. Signed-wraparound / empty bounds safety (lo > hi, single-element).
local out = {}
for _, n in ipairs({0, 1, 2, 3, 4, 5, 6, 7, 100, 101}) do
  local x, y1, y2, y3 = {}, {}, {}, {}
  for i = 1, n do x[i] = (i % 7) * 0.375 - 1.0; y1[i] = 0.0; y2[i] = 0.0; y3[i] = 0.0 end
  divSumLeft(x, y1, 1, n)
  divSumRight(x, y2, n)
  sqrtSum(x, y3, n)
  if n == 0 then
    out[#out+1] = "0"
  else
    out[#out+1] = string.format("%d:%.17g:%.17g:%.17g", n, y1[n], y2[n], y3[n])
  end
end

-- 5. Non-zero lo bound (lo = 3, hi = 9).
local x5, y5 = {}, {}
for i = 1, 12 do x5[i] = i * 0.5; y5[i] = 0.0 end
divSumLeft(x5, y5, 3, 9)
out[#out+1] = string.format("lo3:%.17g:%.17g", y5[3], y5[9])

return table.concat(out, "|")
`
	sJIT, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sJIT.Close()
	sJIT.SetJITEnabled(true)
	clJIT, err := sJIT.loadChunkString(src, "=inner_unroll2", "t", NilValue(), false, false, false)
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
	clInterp, err := sInterp.loadChunkString(src, "=inner_unroll2", "t", NilValue(), false, false, false)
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
		t.Logf("PUC5.5.1 parity PASS (%d bytes)", len(gotJIT))
	}

	// Verify IR unrolling triggers on DivF reduction (6 -> 10 blocks) and rejects AddF-only loop.
	irCases := []struct {
		name       string
		helper     string
		body       string
		wantBlocks int
	}{
		{
			name:       "div_reduction_unrolls_to_10",
			helper:     "local function f(i, j) local ij = i+j-1; return 1.0 / (ij * (ij-1) * 0.5 + i) end",
			body:       "a = a + x[j] * f(i, j)",
			wantBlocks: 10,
		},
		{
			name:       "pure_mul_add_stays_6",
			helper:     "local function f(i, j) return 0.5 end",
			body:       "a = a + x[j] * f(i, j)",
			wantBlocks: 6,
		},
	}
	for _, tc := range irCases {
		t.Run(tc.name, func(t *testing.T) {
			irSrc := fmt.Sprintf(`
%s
local function run(x, y, N)
  for i = 1, N do
    local a = 0
    for j = 1, N do %s end
    y[i] = a
  end
end
local x, y = {}, {}
for i = 1, 100 do x[i] = 1.0; y[i] = 0.0 end
run(x, y, 100)
run(x, y, 100)
return run, x, y
`, tc.helper, tc.body)
			s, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			s.SetJITEnabled(true)
			cl, err := s.loadChunkString(irSrc, "=ir_unroll", "t", NilValue(), false, false, false)
			if err != nil {
				t.Fatal(err)
			}
			res, err := s.Call(cl)
			if err != nil {
				t.Fatal(err)
			}
			fn := s.asClosure(res[0])
			bp := s.boundProtoOf(fn)
			var regs [256]Value
			regs[0], regs[1], regs[2] = res[1], res[2], IntValue(100)
			fb := collectJITFeedback(s, fn, bp, &regs, true)
			optRegs := ir.OptimizeProto(bp.proto, fb, 6, 12, 32)
			found := false
			for _, rg := range optRegs {
				if rg.HasInnerWhile {
					found = true
					if len(rg.Blocks) != tc.wantBlocks {
						t.Fatalf("case %s: got %d blocks, want %d", tc.name, len(rg.Blocks), tc.wantBlocks)
					}
				}
			}
			if !found {
				t.Fatalf("case %s: no HasInnerWhile region found", tc.name)
			}
		})
	}
}

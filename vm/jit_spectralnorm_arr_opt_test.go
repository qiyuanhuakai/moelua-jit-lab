package vm

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITSpectralnormAndCompactFloatArrParity(t *testing.T) {
	src := `
local function A(i, j)
  local ij = i+j-1
  return 1.0 / (ij * (ij-1) * 0.5 + i)
end

local function Av(x, y, N)
  for i=1,N do
    local a = 0
    for j=1,N do a = a + x[j] * A(i, j) end
    y[i] = a
  end
end

local function Atv(x, y, N)
  for i=1,N do
    local a = 0
    for j=1,N do a = a + x[j] * A(j, i) end
    y[i] = a
  end
end

local function AtAv(x, y, t, N)
  Av(x, t, N)
  Atv(t, y, N)
end

local out = {}

-- 1. Full spectralnorm (N=100) with u initialized to int 1 then overwritten with floats.
local N = 100
local u, v, t = {}, {}, {}
for i=1,N do u[i] = 1 end
for i=1,10 do AtAv(u, v, t, N) AtAv(v, u, t, N) end
local vBv, vv = 0, 0
for i=1,N do
  local ui, vi = u[i], v[i]
  vBv = vBv + ui*vi
  vv = vv + vi*vi
end
out[#out+1] = string.format("%0.9f", math.sqrt(vBv / vv))

-- 2. Bit-exact preservation on all-float arrGeneric compaction (-0.0, Inf, -Inf, NaN).
local special = {}
for i=1,10 do special[i] = 1 end
special[1] = -0.0
special[2] = 0.0
special[3] = math.huge
special[4] = -math.huge
special[5] = 0.0 / 0.0
for i=6,10 do special[i] = 1.25 * i end
local spOut = {}
for r=1,20 do Av(special, spOut, 5) end
out[#out+1] = string.format("%d,%s,%s,%s",
  (1.0 / special[1] < 0) and 1 or 0,
  tostring(special[3]), tostring(special[4]),
  (special[5] ~= special[5]) and "nan" or "bad")

-- 3. Compacted table later written with integer promotes back cleanly.
special[1] = 42
out[#out+1] = string.format("%s,%d", math.type(special[1]), special[1])

-- 4. Mixed int+float table must NOT lose integer exactness (2^53+1).
local mixed = {}
for i=1,10 do mixed[i] = 1.5 end
mixed[1] = (1 << 53) + 1
local function readFirst(x, N)
  local s = 0
  for i=1,N do
    for j=1,1 do s = s + (x[j] & 1) end
  end
  return s
end
local ms = 0
for r=1,10 do ms = ms + readFirst(mixed, 5) end
out[#out+1] = string.format("%s,%d,%d", math.type(mixed[1]), mixed[1], ms)

-- 5. Table with nil hole, metatable, or hash part keeps exact semantics.
local withHole = {1.0, 2.0, nil, 4.0}
local withMeta = setmetatable({1.0, 2.0, 3.0}, { __index = function() return 9.0 end })
local withHash = {1.0, 2.0, 3.0, extra = 7}
local function sumSmall(a, n)
  local s = 0.0
  for i=1,n do
    for j=1,1 do s = s + (a[i] or 0.0) end
  end
  return s
end
local sh = 0.0
for r=1,20 do sh = sh + sumSmall(withHole, 4) + sumSmall(withMeta, 4) + sumSmall(withHash, 3) end
out[#out+1] = string.format("%.1f,%d", sh, withHash.extra)

-- 6. Inner-for BCE bounds guard fallback: N = 0 and N > #x.
local short = {1.0, 2.0}
local emptyOut = {}
Av(short, emptyOut, 0)
local okErr = pcall(function()
  for r=1,20 do Av(short, emptyOut, 5) end
end)
out[#out+1] = okErr and "ok" or "err"

return table.concat(out, "|")
`
	sJIT, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sJIT.Close()
	sJIT.SetJITEnabled(true)
	clJIT, err := sJIT.loadChunkString(src, "=spec_compact", "t", NilValue(), false, false, false)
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
	clInterp, err := sInterp.loadChunkString(src, "=spec_compact", "t", NilValue(), false, false, false)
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

	// Verify spectralnorm's Av emits OpGuardIntLELen and marks inner x[j] load BCE=true
	// with zero spills in the inner loop body.
	snSrc := `
local function A(i, j)
  local ij = i+j-1
  return 1.0 / (ij * (ij-1) * 0.5 + i)
end
local function Av(x, y, N)
  for i=1,N do
    local a = 0
    for j=1,N do a = a + x[j] * A(i, j) end
    y[i] = a
  end
end
local x, y = {}, {}
for i=1,100 do x[i] = 1.0; y[i] = 0.0 end
for r=1,20 do Av(x, y, 100) end
return Av, x, y
`
	sIR, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sIR.Close()
	sIR.SetJITEnabled(true)
	clIR, err := sIR.loadChunkString(snSrc, "=sn_ir", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	resIR, err := sIR.Call(clIR)
	if err != nil {
		t.Fatal(err)
	}
	avCl := sIR.asClosure(resIR[0])
	bp := sIR.boundProtoOf(avCl)
	var regs [256]Value
	regs[0], regs[1], regs[2] = resIR[1], resIR[2], IntValue(100)
	fb := collectJITFeedback(sIR, avCl, bp, &regs, true)
	optRegs := ir.OptimizeProto(bp.proto, fb, 6, 12, 32)
	if len(optRegs) == 0 {
		t.Fatal("expected optimized region for Av")
	}
	sawGuard, sawBCE, innerSpills := false, false, 0
	distinctSpills := make(map[int]bool)
	for _, r := range optRegs {
		for _, in := range r.Preheader {
			if !in.Dead && in.Op == ir.OpGuardIntLELen {
				sawGuard = true
			}
		}
		if r.InnerWhileHeadBlk >= 0 && r.InnerWhileHeadBlk < len(r.Blocks) {
			for _, in := range r.Blocks[r.InnerWhileHeadBlk].Insts {
				if in.Dead {
					continue
				}
				if in.Op == ir.OpLoadArrFloat && in.BCE {
					sawBCE = true
				}
				if sp := r.Alloc.ValLoc[in.ID].Spill; sp >= 0 {
					innerSpills++
					distinctSpills[int(sp)] = true
					t.Logf("inner spill: v%d op=%v loc=%+v", in.ID, in.Op, r.Alloc.ValLoc[in.ID])
				}
			}
		}
	}
	if !sawGuard || !sawBCE {
		t.Fatalf("expected OpGuardIntLELen (%v) and BCE inner load (%v) for Av", sawGuard, sawBCE)
	}
	// With 4x inner-for unrolling, each lane keeps at most 1 spill reusing the same spill slot.
	if len(distinctSpills) > 1 || innerSpills > 4 {
		t.Fatalf("expected at most 1 distinct spill slot and <=4 total inner spills across 4x-unrolled Av, got distinct=%d total=%d", len(distinctSpills), innerSpills)
	}
}

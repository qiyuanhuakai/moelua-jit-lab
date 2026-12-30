//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITTrack3SparseGatherDotParity(t *testing.T) {
	src := `
local function sparse_mult(n, cycles, vy, val, row, col, vx)
  for _ = 1, cycles do
    for r = 1, n do
      local sum = 0.0
      for i = row[r], row[r + 1] - 1 do
        sum = sum + vx[col[i]] * val[i]
      end
      vy[r] = sum
    end
  end
end
local function run_nr(nr, special)
  local n = 12
  local vx, vy, val, col, row = {}, {}, {}, {}, {}
  for i = 1, n do vx[i] = i * 0.25 - 1.0 end
  row[1] = 1
  local pos = 1
  for r = 1, n do
    row[r + 1] = pos + nr
    for k = 0, nr - 1 do
      col[pos + k] = ((r + k) % n) + 1
      val[pos + k] = (r * 0.5) - (k * 0.125)
    end
    pos = pos + nr
  end
  if special == 1 then
    vx[2] = -0.0
    val[1] = -0.0
    vx[3] = math.huge
  elseif special == 2 then
    val[2] = 0.0 / 0.0
  end
  sparse_mult(n, 40, vy, val, row, col, vx)
  local parts = {}
  for r = 1, n do
    local v = vy[r]
    if v ~= v then
      parts[#parts + 1] = "nan"
    elseif v == 0.0 and 1.0 / v < 0 then
      parts[#parts + 1] = "-0"
    else
      parts[#parts + 1] = string.format("%.17g", v)
    end
  end
  return table.concat(parts, ";")
end
local out = {}
for _, nr in ipairs({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12}) do
  out[#out + 1] = run_nr(nr, 0)
end
out[#out + 1] = run_nr(5, 1)
out[#out + 1] = run_nr(5, 2)
return table.concat(out, "|")`
	runLua3Way(t, "sparse_gather_dot", src)
	if lua55 := `D:\moeluajitlab\work35\lua55.exe`; fileExists(lua55) {
		wantOut, err := exec.Command(lua55, "-e", "print((function()\n"+src+"\nend)())").CombinedOutput()
		if err != nil {
			t.Fatalf("lua55 failed: %v\n%s", err, string(wantOut))
		}
		got, err := runLuaProgram(t, src, true)
		if err != nil {
			t.Fatalf("jit failed: %v", err)
		}
		if strings.TrimSpace(got) != strings.TrimSpace(string(wantOut)) {
			t.Fatalf("PUC mismatch:\ngot:  %q\nwant: %q", strings.TrimSpace(got), strings.TrimSpace(string(wantOut)))
		}
	}
}

func TestJITTrack3RejectsUnknownUnaryCallInScan(t *testing.T) {
	// Outer loop calls math.floor (not an intrinsic); scan must reject outer cleanly
	// so OptimizeProto immediately falls back to compiling the inner step-1 loop.
	src := `
local floor = math.floor
return function(n, nr, row, col)
  for r = 1, n do
    local step = floor(r / nr)
    if step < 1 then step = 1 end
    local rr = row[r]
    row[r + 1] = rr + nr
    for i = 0, nr - 1 do
      col[i + 1] = 1 + i * nr
    end
  end
end`
	p, err := compiler.Compile("=sparse_init", src)
	if err != nil {
		t.Fatal(err)
	}
	fn := p.Protos[0]
	cands := ir.DiscoverLoops(fn)
	if len(cands) == 0 || cands[0].InnerWhile == nil || !cands[0].InnerWhile.IsFor {
		t.Fatalf("expected nested IsFor candidate, got %+v", cands)
	}
	fb := &ir.Feedback{EnableSIMD: true, ArrKinds: map[uint8]uint8{2: ir.ArrKindInt, 3: ir.ArrKindInt}}
	if reg := ir.BuildLoopRegion(fn, cands[0], fb); reg != nil {
		t.Fatalf("expected outer loop with math.floor to be rejected cleanly in BuildLoopRegion")
	}
	regs := ir.OptimizeProto(fn, fb, 6, 12, 32)
	if regs[cands[0].InnerWhile.EntryPC] == nil {
		ic := ir.LoopCandidate{
			Kind:         ir.LoopForInt,
			EntryPC:      cands[0].InnerWhile.EntryPC,
			BodyPC:       cands[0].InnerWhile.BodyPC,
			EndPC:        cands[0].InnerWhile.EndPC,
			ExitPC:       cands[0].InnerWhile.EndPC + 1,
			ForBase:      cands[0].InnerWhile.ForBase,
			HasConstStep: true,
			ConstStep:    cands[0].InnerWhile.ConstStep,
		}
		t.Fatalf("expected inner loop EntryPC=%d to compile via fallback (regs=%v, innerBuild=%v)",
			cands[0].InnerWhile.EntryPC, regs, ir.BuildLoopRegion(fn, ic, fb))
	}
}

func TestJITTrack3UnaryCallFeedbackDrivenNoNameHeuristic(t *testing.T) {
	// Renamed local holding math.sqrt must be accepted via fb.IntrinsicCalls[pc],
	// while a local named "sqrt" without intrinsic feedback must be rejected.
	src := `
local f = math.sqrt
local function custom(x) return x + 1 end
local sqrt = custom
return function(n, a)
  local s = 0.0
  for i = 1, n do
    s = s + f(a[i])
  end
  return s
end, function(n, a)
  local s = 0.0
  for i = 1, n do
    s = s + sqrt(a[i])
  end
  return s
end`
	p, err := compiler.Compile("=unary_fb", src)
	if err != nil {
		t.Fatal(err)
	}
	callPC := func(fn *bytecode.Proto) int {
		for pc, w := range fn.Code {
			if w.Op() == bytecode.OP_CALL {
				return pc
			}
		}
		t.Fatalf("no OP_CALL found")
		return -1
	}
	fnRenamed := p.Protos[1]
	cRenamed := ir.DiscoverLoops(fnRenamed)[0]
	fbRenamed := &ir.Feedback{
		ArrKinds: map[uint8]uint8{1: ir.ArrKindFloat},
		IntrinsicCalls: map[int]ir.IntrinsicCall{
			callPC(fnRenamed): {Kind: ir.IntrinsicSqrt, FromLocal: false, SrcIdx: 0},
		},
	}
	if reg := ir.BuildLoopRegion(fnRenamed, cRenamed, fbRenamed); reg == nil {
		t.Fatalf("expected renamed math.sqrt to build via IntrinsicCalls feedback")
	}
	fnShadow := p.Protos[2]
	cShadow := ir.DiscoverLoops(fnShadow)[0]
	fbShadow := &ir.Feedback{
		ArrKinds: map[uint8]uint8{1: ir.ArrKindFloat},
	}
	if reg := ir.BuildLoopRegion(fnShadow, cShadow, fbShadow); reg != nil {
		t.Fatalf("expected local named sqrt without intrinsic feedback to be rejected")
	}
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITP0ResolvedNativeHintsInternal(t *testing.T) {
	run := func(src string) *boundProto {
		t.Helper()
		s := NewTestState()
		s.SetJITEnabled(true)
		t.Cleanup(func() { s.Close() })
		p, err := compiler.Compile("@p0", src)
		if err != nil {
			t.Fatalf("Compile: %v", err)
		}
		cl, err := s.Load(p)
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		res, err := s.Call(ClosureValue(cl))
		if err != nil {
			t.Fatalf("Call: %v", err)
		}
		if len(res) != 1 || !res[0].IsClosure() {
			t.Fatalf("expected 1 closure return, got %d", len(res))
		}
		return s.boundProtoOf(s.asClosure(res[0]))
	}

	// 1. Name-based scanning MUST return 0 when fb == nil, even for "mid"/"floor".
	bpMid := run(`local mid = math.floor; local function target() local s=0.0; for i=1,20003 do s=s+mid(i/3.0) end; return s end; target(); return target`)
	bpFloor := run(`local floor = math.floor; local function target() local s=0.0; for i=1,20003 do s=s+floor(i/3.0) end; return s end; target(); return target`)
	bpRD := run(`local roundDown = math.floor; local function target() local s=0.0; for i=1,20003 do s=s+roundDown(i/3.0) end; return s end; target(); return target`)
	bpStrip := run(`local function mk() local rd = math.floor; local s=0.0; for i=1,20003 do s=s+rd(i/3.0) end; return s end; local target = assert(load(string.dump(mk, true))); target(); return target`)

	for name, bp := range map[string]*boundProto{"mid": bpMid, "floor": bpFloor, "roundDown": bpRD, "stripped": bpStrip} {
		if h := scanStaticCallHints(bp.proto, nil); h != 0 {
			t.Fatalf("%s: Tier-1 scanStaticCallHints(p, nil) = %#x, want 0", name, h)
		}
		if bp.observedNatives&uint16(hintFloor) == 0 {
			t.Fatalf("%s: bp.observedNatives = %#x, missing hintFloor (%#x)", name, bp.observedNatives, hintFloor)
		}
		if h := scanStaticCallHints(bp.proto, &ir.Feedback{ObservedNatives: bp.observedNatives}); h&hintFloor == 0 {
			t.Fatalf("%s: Tier-2 hint missing hintFloor", name)
		}
	}

	// 2. Same-name non-builtin MUST NOT set hintFloor.
	bpFake := run(`local floor = function(x) return x + 1.5 end; local function target() local s=0.0; for i=1,5000 do s=s+floor(i*0.5) end; return s end; target(); return target`)
	if bpFake.observedNatives&uint16(hintFloor) != 0 {
		t.Fatalf("same-name non-builtin falsely set hintFloor: %#x", bpFake.observedNatives)
	}
}

func TestJITP0MixedLoopsUpgradesToTier2Internal(t *testing.T) {
	s := NewTestState()
	s.SetJITEnabled(true)
	t.Cleanup(func() { s.Close() })
	src := `local function target(n)
	local s = 0.0
	for i = 1, n // 16 do
		local t = {x = 1.5}
		s = s + t.x
	end
	local o = {x = 2.5}
	for i = 1, n do
		s = s + o.x
	end
	return s
end
local r = target(262144)
return target, r`
	p, err := compiler.Compile("@mixed", src)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	cl, err := s.Load(p)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	res, err := s.Call(ClosureValue(cl))
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if len(res) != 2 || !res[0].IsClosure() {
		t.Fatalf("unexpected returns: %d", len(res))
	}
	bp := s.boundProtoOf(s.asClosure(res[0]))
	jf := s.jit.funcs[bp.protoIdx]
	if jf == nil || jf.tier < 2 {
		t.Fatalf("expected mixed_loops target to upgrade to Tier-2, got jf=%v tier=%d", jf != nil, func() uint8 {
			if jf == nil {
				return 0
			}
			return jf.tier
		}())
	}
	if jf.tier2Recompiles != 0 {
		t.Fatalf("expected single clean Tier-2 upgrade (tier2Recompiles=0), got %d", jf.tier2Recompiles)
	}
}

func TestJITP0NativeHintGatingAndNoSpuriousDepArr(t *testing.T) {
	run := func(src string) (*State, *boundProto, *jitFunc) {
		t.Helper()
		s := NewTestState()
		s.SetJITEnabled(true)
		t.Cleanup(func() { s.Close() })
		p, err := compiler.Compile("@hintgate", src)
		if err != nil {
			t.Fatalf("Compile: %v", err)
		}
		cl, err := s.Load(p)
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		res, err := s.Call(ClosureValue(cl))
		if err != nil {
			t.Fatalf("Call: %v", err)
		}
		if len(res) != 1 || !res[0].IsClosure() {
			t.Fatalf("expected 1 closure return, got %d", len(res))
		}
		bp := s.boundProtoOf(s.asClosure(res[0]))
		return s, bp, s.jit.funcs[bp.protoIdx]
	}

	// 1. A Tier-2 function calling math.sqrt once must NOT trigger a Tier-2 recompile.
	_, bpOnce, jfOnce := run(`
local function target(n)
	local x = {}
	for i = 1, n do x[i] = i * 1.0 end
	local s = 0.0
	for i = 1, n do s = s + x[i] end
	local r = math.sqrt(s)
	return r
end
target(5000)
return target`)
	if jfOnce == nil || jfOnce.tier != 2 {
		t.Fatalf("expected Tier-2 target, got %+v", jfOnce)
	}
	if jfOnce.tier2Recompiles != 0 {
		t.Fatalf("single math.sqrt triggered spurious Tier-2 recompile: %d", jfOnce.tier2Recompiles)
	}
	if bpOnce.observedNatives&uint16(hintSqrt) == 0 || jfOnce.observedNatives&uint16(hintSqrt) != 0 {
		t.Fatalf("unexpected native hint state: bp=%#x jf=%#x", bpOnce.observedNatives, jfOnce.observedNatives)
	}

	// 2. A Tier-1 function calling floor fewer than jitNativeHintThreshold times
	//    (even with a callee poll firing in between) must stay Tier-1.
	_, bpCold, jfCold := run(`
local floor = math.floor
local function helper(t, n)
	for i = 1, n do t[i] = i * 0.5 end
end
local function target(n)
	local _ = floor(n / 5)
	local t = {}
	helper(t, 5000)
	local col = {}
	for r = 1, n do
		local step = floor(r / 5)
		col[r] = step
	end
	return col[n]
end
target(55)
return target`)
	if jfCold == nil || jfCold.tier != 1 {
		t.Fatalf("expected cold floor setup function to stay Tier-1, got tier=%d", func() uint8 {
			if jfCold == nil {
				return 0
			}
			return jfCold.tier
		}())
	}
	if bpCold.observedNatives&uint16(hintFloor) == 0 {
		t.Fatalf("expected bp.observedNatives to record hintFloor, got %#x", bpCold.observedNatives)
	}

	// 3. Hot aliased math.floor (>= jitNativeHintThreshold) upgrades cleanly to Tier-2
	//    with hintFloor baked in, depArrCount==0 (no optimized loop), and nativeCallHits reset.
	_, bpHot, jfHot := run(`
local rd = math.floor
local function target(n)
	local s = 0.0
	for i = 1, n do s = s + rd(i / 3.0) end
	return s
end
target(3000)
return target`)
	if jfHot == nil || jfHot.tier != 2 {
		t.Fatalf("expected hot floor function to upgrade to Tier-2, got %+v", jfHot)
	}
	if jfHot.observedNatives&uint16(hintFloor) == 0 {
		t.Fatalf("expected hintFloor baked into Tier-2 code, got %#x", jfHot.observedNatives)
	}
	if jfHot.depArrCount != 0 {
		t.Fatalf("expected depArrCount==0 for non-loop Tier-2 native-hint upgrade, got %d", jfHot.depArrCount)
	}
	if bpHot.nativeCallHits != 0 {
		t.Fatalf("expected nativeCallHits reset to 0 after Tier-2 publish, got %d", bpHot.nativeCallHits)
	}
}

// TestJITOSRMemLimitNoCompileStorm verifies that when compileJITNow declines due to
// SetMemoryLimit, the OSR backward-edge counter resets (backing off by jitLoopOSRThreshold
// trips instead of re-entering compileJITNow on every subsequent loop iteration), and
// recovers cleanly once memory headroom returns.
func TestJITOSRMemLimitNoCompileStorm(t *testing.T) {
	s := NewTestState()
	s.SetJITEnabled(true)
	defer s.Close()

	p, err := compiler.Compile("@osr_memlimit", `
function target(n)
	local sum = 0
	for i = 1, n do
		sum = sum + i
	end
	return sum
end
return target`)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	cl, err := s.Load(p)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	res, err := s.Call(ClosureValue(cl))
	if err != nil || len(res) != 1 || !res[0].IsClosure() {
		t.Fatalf("load target failed: res=%v err=%v", res, err)
	}
	targetVal := res[0]
	bp := s.boundProtoOf(s.asClosure(targetVal))
	if !s.jit.ensureIdx(s, bp.protoIdx) {
		t.Fatalf("ensureIdx failed")
	}
	s.CollectFull()

	// Set a tight memory limit that cannot fit jitFuncStructBytes so compileJITNow returns nil.
	s.SetMemoryLimit(s.MemoryUsage() + jitFuncStructBytes - 1)

	// 49 iterations = 48 backward edges = exactly 1 jitLoopOSRThreshold trigger + backoff reset to 0.
	out, err := s.Call(targetVal, IntValue(jitLoopOSRThreshold+1))
	if err != nil {
		t.Fatalf("Call under tight memLimit failed: %v", err)
	}
	want49 := int64((jitLoopOSRThreshold + 1) * (jitLoopOSRThreshold + 2) / 2)
	if len(out) != 1 || !out[0].IsInt() || out[0].Int() != want49 {
		t.Fatalf("got %v, want %d", out, want49)
	}
	if s.jit.entries[bp.protoIdx] != jitEntryCold || s.jit.funcs[bp.protoIdx] != nil {
		t.Fatalf("expected proto to remain cold under tight memLimit, entry=%#x func=%v",
			s.jit.entries[bp.protoIdx], s.jit.funcs[bp.protoIdx] != nil)
	}
	if trips := s.jit.hotness[bp.protoIdx] >> 4; trips != 0 {
		t.Fatalf("expected OSR trips to reset to 0 after memLimit backoff, got %d", trips)
	}

	// Lift the memory limit and verify the loop subsequently OSR-compiles and returns exact sum.
	s.SetMemoryLimit(0)
	out2, err := s.Call(targetVal, IntValue(200))
	if err != nil {
		t.Fatalf("Call after lifting memLimit failed: %v", err)
	}
	if len(out2) != 1 || !out2[0].IsInt() || out2[0].Int() != 20100 {
		t.Fatalf("got %v, want 20100", out2)
	}
	if s.jit.funcs[bp.protoIdx] == nil {
		t.Fatalf("expected proto to OSR-compile after lifting memLimit")
	}
}

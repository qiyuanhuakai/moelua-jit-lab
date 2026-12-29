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
		s := NewState()
		s.SetJITEnabled(true)
		t.Cleanup(func() { s.Close() })
		if err := s.OpenLibs(LibAll); err != nil {
			t.Fatalf("OpenLibs: %v", err)
		}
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
		if bp.observedNatives&uint8(hintFloor) == 0 {
			t.Fatalf("%s: bp.observedNatives = %#x, missing hintFloor (%#x)", name, bp.observedNatives, hintFloor)
		}
		if h := scanStaticCallHints(bp.proto, &ir.Feedback{ObservedNatives: bp.observedNatives}); h&hintFloor == 0 {
			t.Fatalf("%s: Tier-2 hint missing hintFloor", name)
		}
	}

	// 2. Same-name non-builtin MUST NOT set hintFloor.
	bpFake := run(`local floor = function(x) return x + 1.5 end; local function target() local s=0.0; for i=1,5000 do s=s+floor(i*0.5) end; return s end; target(); return target`)
	if bpFake.observedNatives&uint8(hintFloor) != 0 {
		t.Fatalf("same-name non-builtin falsely set hintFloor: %#x", bpFake.observedNatives)
	}
}

func TestJITP0MixedLoopsUpgradesToTier2Internal(t *testing.T) {
	s := NewState()
	s.SetJITEnabled(true)
	t.Cleanup(func() { s.Close() })
	if err := s.OpenLibs(LibAll); err != nil {
		t.Fatalf("OpenLibs: %v", err)
	}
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

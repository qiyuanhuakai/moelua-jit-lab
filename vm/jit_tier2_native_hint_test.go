//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func TestJITTier2NativeHintLoopFreeUpgradeAndDeferral(t *testing.T) {
	// 1. Loop-free proto hitting jitNativeHintThreshold with an untaken empty OP_SELF IC
	// must upgrade cleanly to Tier-2 instead of freezing forever at Tier-1.
	t.Run("warmed_native_hint_upgrades_past_untaken_self", func(t *testing.T) {
		src := `
local obj = { input = string.rep("0123456789ABCDEF", 16), idx = 1 }
function obj:read_char()
	if self.idx <= #self.input then
		local r = self.input:sub(self.idx)
		return r
	else
		return self:missing_unused()
	end
end
local s = 0
for k = 1, 200 do
	obj.idx = ((k - 1) % #obj.input) + 1
	s = s + string.byte(obj:read_char())
end
return obj.read_char, s`
		s := NewState()
		defer s.Close()
		if err := s.OpenLibs(LibAll); err != nil {
			t.Fatal(err)
		}
		s.SetJITEnabled(true)
		p, err := compiler.Compile("=hint_upgrade", src)
		if err != nil {
			t.Fatal(err)
		}
		cl, err := s.Load(p)
		if err != nil {
			t.Fatal(err)
		}
		res, err := s.Call(ClosureValue(cl))
		if err != nil {
			t.Fatal(err)
		}
		bp := s.boundProtoOf(s.asClosure(res[0]))
		jf := s.jit.funcs[bp.protoIdx]
		if jf == nil || jf.tier < 2 {
			var tier uint8
			var hits uint16
			if jf != nil {
				tier = jf.tier
			}
			if bp != nil {
				hits = bp.nativeCallHits
			}
			t.Fatalf("expected loop-free warmed native-hint proto to upgrade to tier>=2, got tier=%d hits=%d obs=%#x", tier, hits, bp.observedNatives)
		}
	})

	// 2. Loop-free recursive proto with empty OP_SELF ICs and NO hot native hint
	// must continue deferring (must NOT permanently clear hasFeedbackQ before OP_SELF warms).
	t.Run("loop_free_empty_self_without_native_hint_defers", func(t *testing.T) {
		src := `
local Node = {}
Node.__index = Node
function Node:tail(n)
	if n <= 0 then
		return self
	end
	if self.next then
		return self.next:tail(n - 1)
	end
	return self
end
local b = setmetatable({}, Node)
for i = 1, 200 do
	b:tail(0)
end
return Node.tail`
		s := NewState()
		defer s.Close()
		if err := s.OpenLibs(LibAll); err != nil {
			t.Fatal(err)
		}
		s.SetJITEnabled(true)
		p, err := compiler.Compile("=self_defer", src)
		if err != nil {
			t.Fatal(err)
		}
		cl, err := s.Load(p)
		if err != nil {
			t.Fatal(err)
		}
		res, err := s.Call(ClosureValue(cl))
		if err != nil {
			t.Fatal(err)
		}
		fnCl := s.asClosure(res[0])
		bp := s.boundProtoOf(fnCl)
		if bp == nil {
			t.Fatal("missing boundProto")
		}
		jf := s.jit.funcs[bp.protoIdx]
		if jf == nil {
			t.Fatal("expected compiled jitFunc for Node:tail")
		}
		jf.hasFeedbackQ = true
		var regs [256]Value
		s.maybeUpgradeTier2(fnCl, bp, &regs)
		if jf.tier != 1 || !jf.hasFeedbackQ || jf.tier2Recompiles == 0 {
			t.Fatalf("expected loop-free empty-OP_SELF proto to defer (tier=1 hasFeedbackQ=true recompiles>0), got tier=%d hasFeedbackQ=%v recompiles=%d",
				jf.tier, jf.hasFeedbackQ, jf.tier2Recompiles)
		}
	})
}

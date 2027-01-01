//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITCallbackFusionIR(t *testing.T) {
	for _, tc := range []struct {
		body string
		fuse bool
	}{
		{"s = s - 3*x", true},
		{"s = s + (x % 11) // -3", true},
		{"s = s % 0", false},
		{"s = s // x", false},
		{"local y = scale*x; s = s+y", true},
		{"s = s+x; scale = scale+1", false},
		{"s = s + x; s = s + 1", false},
		{"s = s + x; if x < 0 then s = -s end", false},
	} {
		p, err := compiler.Compile("=fusion", "local s,scale=0,2; local function visit(x) "+tc.body+" end; return function(n,f) for i=1,n do f(i) end end")
		if err != nil {
			t.Fatal(err)
		}
		callee, caller := p.Protos[0], p.Protos[1]
		kinds := make([]ir.CalleeUpvalKind, len(callee.Upvalues))
		for j := range kinds {
			kinds[j] = ir.CalleeUpvalClosedInt
		}
		fb := &ir.Feedback{InlineCalls: make(map[int]*ir.InlineTarget)}
		for pc, w := range caller.Code {
			if w.Op() == bytecode.OP_CALL {
				fb.InlineCalls[pc] = &ir.InlineTarget{
					ProtoIdx: 1, Proto: callee, NumParams: 1, FromLocal: true, LocalSlot: 1,
					UpvalKinds: kinds,
				}
			}
		}
		regs := ir.OptimizeProto(caller, fb, 6, 12, 32)
		if !tc.fuse {
			if len(regs) != 0 {
				t.Fatalf("unexpected fusion for %s", tc.body)
			}
			continue
		}
		if len(regs) != 1 {
			t.Fatalf("expected one fused loop for %s", tc.body)
		}
		r := firstLoopReg(regs)
		var proto, update bool
		guards := 0
		for _, in := range r.Preheader {
			proto = proto || in.Op == ir.OpGuardCalleePro
			if in.Op == ir.OpGuardCalleeClosedInt && !in.Dead {
				guards++
			}
		}
		for _, v := range r.Vars {
			update = update || v.IsClosedUV && v.Written
		}
		if len(kinds) == 2 {
			if update {
				t.Fatal("potentially aliased captures must not be promoted")
			}
			for _, blk := range r.Blocks {
				for _, in := range blk.Insts {
					update = update || in.Op == ir.OpStoreClosedInt && !in.Dead
				}
			}
		}
		if !proto || guards != len(kinds) || !update {
			t.Fatalf("missing guarded capture update in %s", r.String())
		}
	}
}

func TestJITCallbackFusionRecovery(t *testing.T) {
	runLua3Way(t, "callback-recovery", `
local function traverse(a,n,f) for i=1,n do f(a[i]) end end
local function counter(s)
  return function(x) s=s+x end, function() return s end
end
local a={}
for i=1,20000 do a[i]=i end
local f,get=counter(0)
local g,get2=counter(5)
traverse(a,20000,f)
traverse(a,20000,g)
-- Exit after thousands of successful updates, then switch type and target.
local ok=pcall(traverse,a,20001,f)
print(ok,get(),get2())
setmetatable(a,{__index=function() return 0.5 end})
traverse(a,20001,f)
traverse(a,20000,f)
local diff=0
traverse(a,1000,function(x) diff=diff-x end)
print(get(),get2(),diff)
`)
}

func TestJITCallbackFusionAliasedCaptures(t *testing.T) {
	runLua3Way(t, "aliased-captures", `
local function make(scale,total)
  local function visit(v)
    local y=scale+v
    total=total+y
  end
  return visit,function() return total end
end
local function walk(n,f) for i=1,n do f(i) end end
local f,get=make(-4,12)
walk(10000,f)
local old=get()
debug.upvaluejoin(f,1,f,2)
walk(10000,f)
local joined=get()
local g,check=make(0.5,0)
walk(10000,g)
print(old,joined,check())
`)
}

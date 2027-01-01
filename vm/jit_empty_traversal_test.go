//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestEmptyTraversalProof(t *testing.T) {
	for _, tc := range []struct {
		body string
		want bool
	}{
		{"for i=t.lo,t.hi-1 do f(t.a[i]) end", true},
		{"for i=t.lo,t.hi,-2 do f(i) end", true},
		{"for i=t.lo,t.hi,0 do f(i) end", false},
		{"for i=t.lo,t.hi do f(i) end; t.saved=f", false},
		{"for i=t.lo,t.hi do f(i) end; local x=t.missing", false},
		{"for i=t.lo,t.hi do t:save(f) end", false},
	} {
		p, err := compiler.Compile("=empty", "return function(t,f) "+tc.body+" end")
		if err != nil {
			t.Fatal(err)
		}
		sc := &ir.SelfCall{
			MethodProto: p.Protos[0], NumParams: 2, ShapeRef: 1,
			CalleeFieldICs: map[int]ir.FieldFeedback{0: {ShapeRef: 1}, 1: {ShapeRef: 1, Slot: 1}},
		}
		if got := matchEmptyTraversal(sc) != nil; got != tc.want {
			t.Errorf("%s: match=%v", tc.body, got)
		}
	}
}

func TestEmptyTraversalFallback(t *testing.T) {
	const src = `
local methods={}
function methods:walk(fn)
  for i=self.lo,self.hi-1 do fn(i) end
end
local sum,hits=0,0
local list=setmetatable({lo=3,hi=3},{__index=methods})
local function visit(n)
  for i=1,n do list:walk(function(v) sum=sum+v end) end
end
visit(30000)
list.hi=4
visit(1000)
list.hi=4.5
visit(7)
list.hi=nil
setmetatable(list,{__index=function(_,k)
  if k=="hi" then hits=hits+1; return 5 end
  return methods[k]
end})
visit(10)
local saved={}
methods.walk=function(t,fn) saved[#saved+1]=fn end
visit(2)
collectgarbage("collect")
saved[1](11)
return sum..":"..hits..":"..tostring(saved[1]~=saved[2])
`
	off, on := runLeafInlineLua(t, false, src), runLeafInlineLua(t, true, src)
	if off != on {
		t.Fatalf("interpreter=%s JIT=%s", off, on)
	}
}

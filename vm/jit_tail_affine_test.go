//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
	"testing"
)

func TestTailAffine(t *testing.T) {
	const src = `
local function f(n,x)
 if n<=0 then return x end
 return f(n-1,(x*17+n-37)&65535)
end
local function g(n,x)
 if n<=0 then return x end
 return g(n-1,x*x+3)
end
local function h(n,x)
 if n<=0 then return x end
 return h(n-1,(x+1)&37)
end
local function u(n,x)
 if n<=0 then return x end
 return u(n-1, x*7-n+123)
end
local out={}
for _,n in ipairs{-2,0,1,4,31,32,33,1024,8191,8192,8193,65537} do
 out[#out+1]=f(n,-101)
 out[#out+1]=u(n,math.maxinteger-13)
end
local ref=u
u=function(n,x) return 31-n end
local function wrap(n,x) return ref(n,x) end
out[#out+1]=wrap(8000,7)
return table.concat(out,",")
`
	p, err := compiler.Compile("=tail", src)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []bool{true, false, false, true} {
		sub := p.Protos[i]
		if (analyzeTailAffine(sub, ir.AlgDefault) != nil) != want || analyzeTailAffine(sub, 0) != nil || analyzeTailAffine(sub, ir.AlgDefault|ir.AlgDryRun) != nil {
			t.Fatalf("wrong tail plan for proto %d", i)
		}
	}
	off, on := runLeafInlineLua(t, false, src), runLeafInlineLua(t, true, src)
	if off != on {
		t.Fatalf("tail mismatch %s / %s", off, on)
	}
}

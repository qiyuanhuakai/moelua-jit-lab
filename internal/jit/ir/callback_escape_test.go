package ir_test

import (
	"testing"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestCallbackEscape(t *testing.T) {
	for _, tc := range []struct {
		body string
		want bool
	}{
		{"for i=1,n do f(a[i]) end", true},
		{"for i=1,n do f(i) end", true},
		{"for i=a.first,a.last-1 do f(a.data[i]) end", true},
		{"f(n)", true},
		{"return f", false},
		{"a.fn=f; f(n)", false},
		{"local g=f; g(n)", false},
		{"a(f)", false},
		{"local function g() return f end; f(n)", false},
		{"f(a())", false},
		{"local result=f(n)", false},
		{"if n>0 then f(n) end", false},
		{"f(a[f])", false},
		{"f(n); f(n)", false},
		{"f(n); a[1]=n", false},
	} {
		parent, err := compiler.Compile("=callback", "return function(a,n,f) "+tc.body+" end")
		if err != nil {
			t.Fatal(err)
		}
		p := parent.Protos[0]
		use, ok := ir.AnalyzeCallbackEscape(p, 2)
		if ok != tc.want {
			t.Fatalf("%s: proof=%v, want %v", tc.body, ok, tc.want)
		}
		if !ok {
			continue
		}
		mv, call := p.Code[use.MovePC], p.Code[use.CallPC]
		if mv.Op() != bytecode.OP_MOVE || mv.B() != 2 || mv.A() != call.A() || call.Op() != bytecode.OP_CALL || use.ArgCount != 1 {
			t.Fatalf("unexpected callback site for %q: %+v", tc.body, use)
		}
	}
}

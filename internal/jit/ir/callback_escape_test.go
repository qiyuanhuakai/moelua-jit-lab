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
		{"for i=1,n do f((a[i]-n)*3) end", true},
		{"for i=1,n do f((i>>2)&255) end", true},
		{"for i=1,n do f(a[n-i+1]) end", true},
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
		{"f(n+f)", false},
		{"f(f*2)", false},
		{"f(-f)", false},
		{"f(f<<n)", false},
		{"f(n); f=n*3", false},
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

func TestCallbackEscapeRejectsVarargsAndAliasedMM(t *testing.T) {
	for _, suffix := range []string{"", ", ..."} {
		root, err := compiler.Compile("=callback", "return function(a,n,f"+suffix+") f(a+n) end")
		if err != nil {
			t.Fatal(err)
		}
		p := root.Protos[0]
		if suffix == "" {
			// The fast arithmetic operands are safe but the fallback forwards f.
			for pc, w := range p.Code {
				if w.Op() == bytecode.OP_MMBIN {
					p.Code[pc] = w + bytecode.Instruction(2-w.B())<<bytecode.PosB
				}
			}
		}
		if _, ok := ir.AnalyzeCallbackEscape(p, 2); ok {
			t.Fatalf("unsafe callback proof for suffix %q", suffix)
		}
	}
}

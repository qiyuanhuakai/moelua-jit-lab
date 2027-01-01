package vm

import (
	"testing"

	"github.com/yuchanns/moelua/internal/arena"
)

func TestSingleCaptureRedirect(t *testing.T) {
	for _, jit := range []bool{false, true} {
		s, err := NewStateWithLibs(LibAll, true, 0, nil)
		if err != nil {
			t.Fatal(err)
		}
		s.SetJITEnabled(jit)
		// Force both stack captures and inherited captures to outlive the
		// factory. Redirect the active closure while it is on the call stack.
		vals, err := identityRun(s, `
local function make(x)
    local function maker()
        return function(join, me, other)
            if join then join(me, 1, other, 1) end
            return x
        end
    end
    return maker(), function() return x end
end
local a, sibling = make(11)
local b = make(22)
for i=1,128 do assert(a()==11 and b()==22) end
assert(debug.upvalueid(a,1)==debug.upvalueid(sibling,1))
assert(a(debug.upvaluejoin,a,b)==22)
assert(debug.upvalueid(a,1)==debug.upvalueid(b,1))
assert(debug.upvalueid(a,1)~=debug.upvalueid(sibling,1))
debug.setupvalue(a,1,33)
collectgarbage("collect")
assert(a()==33 and b()==33 and sibling()==11)
debug.upvaluejoin(a,1,sibling,1)
assert(a()==11 and b()==33)
debug.upvaluejoin(a,1,b,1)
assert(a()==33 and sibling()==11)
return a, sibling, b
`)
		if err != nil {
			t.Fatalf("jit=%v: %v", jit, err)
		}
		for i, v := range vals {
			cl := s.asClosure(v)
			uv := s.closureUpval(cl, 0)
			want := uv.self + arena.ObjRef(borrowedUpvalWords)
			if cl.nUpvals != 1 || cl.upvalsRef != want || s.arena.SlotSize(cl.self) != 32 {
				t.Fatalf("jit=%v closure %d vector=%d want=%d", jit, i, cl.upvalsRef, want)
			}
		}
		s.Close()
	}
}

package vm

import (
	"testing"

	"github.com/yuchanns/moelua/internal/arena"
)

func TestPackedRecordStorage(t *testing.T) {
	if !OptimizeEnabled {
		return
	}
	for _, jit := range []bool{false, true} {
		s, err := NewStateWithLibs(LibAll, true, 0, nil)
		if err != nil {
			t.Fatal(err)
		}
		s.SetJITEnabled(jit)
		for _, n := range []int{3, 4} {
			obj, err := s.NewTable(0, n)
			if err != nil {
				t.Fatal(err)
			}
			if int(obj.slotsCap) != n || obj.storageRef != arena.NullRef || s.arena.SlotSize(obj.self) != 48+16*n {
				t.Fatalf("record capacity %d, bytes %d", obj.slotsCap, s.arena.SlotSize(obj.self))
			}
		}
		vals, err := identityRun(s, `
local out
local function get(t) return t.c.n + t.d.n end
local key = {}
for i=1,512 do
    local a = {a=1,b=2,c={n=i},d={n=i+1}}
    assert(get(a)==2*i+1)
    if i%3==0 then
        a.e=5
        assert(a.e==5 and get(a)==2*i+1)
    elseif i%3==1 then
        a[key]=6
        assert(a[key]==6 and get(a)==2*i+1)
    end
    out=a
end
collectgarbage("collect")
assert(get(out)==1025)
return out
`)
		if err != nil {
			t.Fatalf("jit=%v: %v", jit, err)
		}
		obj := s.asTable(vals[0])
		if obj.slotsLen != 4 || obj.storageRef != arena.NullRef || s.arena.SlotSize(obj.self) != 112 {
			t.Fatalf("jit=%v four fields escaped the packed slab", jit)
		}
		s.Close()
	}
}

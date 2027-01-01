package vm

import "testing"

func TestGCModeTransitions(t *testing.T) {
	for _, jit := range []bool{false, true} {
		s, err := NewStateWithLibs(LibAll, true, 0, nil)
		if err != nil {
			t.Fatal(err)
		}
		s.SetJITEnabled(jit)
		_, err = identityRun(s, `local function one(raw)
  local mt = {}
  local t = setmetatable({},mt)
  local function write(v)
    if raw then rawset(mt,"__mode",v) else mt.__mode=v end
  end
  for i=1,60 do
    write(nil)
    t[1]={i}
    collectgarbage("collect")
    assert(t[1][1]==i)
    write("v")
    collectgarbage("collect")
    collectgarbage("collect")
    assert(t[1]==nil)
    write("k")
    t[{}]=i
    collectgarbage("collect")
    collectgarbage("collect")
    assert(next(t)==nil)
  end
end
one(false)
one(true)
return 120
`)
		s.Close()
		if err != nil {
			t.Fatalf("jit=%v: %v", jit, err)
		}
	}
}

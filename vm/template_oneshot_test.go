package vm

import (
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"unsafe"
)

type trackingMemRes struct {
	allocs atomic.Int64
	frees  atomic.Int64
	live   atomic.Int64
}

func (r *trackingMemRes) Alloc(size int) ([]byte, error) {
	r.allocs.Add(1)
	r.live.Add(int64(size))
	return make([]byte, size), nil
}

func (r *trackingMemRes) Realloc(buf []byte, newSize int) ([]byte, error) {
	r.live.Add(int64(newSize - len(buf)))
	out := make([]byte, newSize)
	copy(out, buf)
	return out, nil
}

func (r *trackingMemRes) Free(buf []byte) {
	r.frees.Add(1)
	r.live.Add(-int64(len(buf)))
}

func TestOneShotStateParity(t *testing.T) {
	if sz := unsafe.Sizeof(State{}); sz > 880 {
		t.Fatalf("sizeof(vm.State) = %d, exceeds 880", sz)
	}
	masks := []LibMask{LibNone, LibBase, LibSafe, LibAll}
	for _, mask := range masks {
		for _, noEnv := range []bool{false, true} {
			s, err := NewOneShotStateWithLibs(mask, noEnv, 0, nil)
			if err != nil {
				t.Fatalf("NewOneShotStateWithLibs(mask=%v, noEnv=%v): %v", mask, noEnv, err)
			}
			if mask&LibAll == LibAll {
				if _, err := s.SetGCMode(GCGenerational); err != nil {
					s.Close()
					t.Fatalf("SetGCMode(GCGenerational): %v", err)
				}
				src := `
local t = setmetatable({x = 10}, {__index = {y = 32}, __tostring = function(o) return "obj:"..o.x end})
local ok, e = pcall(error)
assert(not ok and e == "<no error object>", tostring(e))
local ok2, e2 = pcall(error, nil)
assert(not ok2 and e2 == "<no error object>", tostring(e2))
local s1 = "dynamic_short_" .. tostring(12345)
local s2 = string.rep("abcdefghij", 8) -- long string > 40B
local s3 = string.rep("abcdefghij", 8)
assert(s2 == s3 and #s2 == 80)
assert(tostring(t) == "obj:10")
assert(t.x + t.y == 42)
assert(math.floor(3.7) == 3)
collectgarbage("collect")
local ok3, e3 = pcall(function() return s1 .. "_" .. tostring(t.x + t.y) end)
assert(ok3 and e3 == "dynamic_short_12345_42", tostring(e3))
return 77
`
				fn, err := s.LoadChunk([]byte(src), "=oneshot", LoadOptions{})
				if err != nil {
					s.Close()
					t.Fatalf("LoadChunk: %v", err)
				}
				v, err := s.CallProtected1(fn, NilValue())
				if err != nil || !v.IsInt() || v.Int() != 77 {
					s.Close()
					t.Fatalf("CallProtected1 got (%v, %v), want (77, nil)", v, err)
				}
			}
			s.Close()
		}
	}
}

func TestOneShotStateEnv(t *testing.T) {
	t.Setenv("LUA_PATH", "/custom/one/?.lua;;")
	t.Setenv("LUA_CPATH", "/custom/c/?.so")

	sEnv, err := NewOneShotStateWithLibs(LibAll, false, 0, nil)
	if err != nil {
		t.Fatalf("NewOneShotStateWithLibs(noEnv=false): %v", err)
	}
	defer sEnv.Close()
	fn, err := sEnv.LoadChunk([]byte(`return package.path, package.cpath`), "=env", LoadOptions{})
	if err != nil {
		t.Fatalf("LoadChunk: %v", err)
	}
	res, err := sEnv.CallProtected(fn, NilValue())
	if err != nil || len(res) != 2 {
		t.Fatalf("CallProtected: %v, len=%d", err, len(res))
	}
	p, cp := sEnv.FormatValue(res[0]), sEnv.FormatValue(res[1])
	if !strings.HasPrefix(p, "/custom/one/?.lua;") || cp != "/custom/c/?.so" {
		t.Fatalf("unexpected package paths: path=%q cpath=%q", p, cp)
	}

	sNoEnv, err := NewOneShotStateWithLibs(LibAll, true, 0, nil)
	if err != nil {
		t.Fatalf("NewOneShotStateWithLibs(noEnv=true): %v", err)
	}
	defer sNoEnv.Close()
	fn2, err := sNoEnv.LoadChunk([]byte(`return package.path, package.cpath`), "=noenv", LoadOptions{})
	if err != nil {
		t.Fatalf("LoadChunk: %v", err)
	}
	res2, err := sNoEnv.CallProtected(fn2, NilValue())
	if err != nil || len(res2) != 2 {
		t.Fatalf("CallProtected: %v, len=%d", err, len(res2))
	}
	if strings.Contains(sNoEnv.FormatValue(res2[0]), "/custom/one") || strings.Contains(sNoEnv.FormatValue(res2[1]), "/custom/c") {
		t.Fatalf("noEnv should ignore env vars: path=%q cpath=%q", sNoEnv.FormatValue(res2[0]), sNoEnv.FormatValue(res2[1]))
	}
}

func TestOneShotStateMemLimitAndResourceCleanup(t *testing.T) {
	// Tiny limit must fail cleanly with ErrorMemory.
	if s, err := NewOneShotStateWithLibs(LibAll, true, 1024, nil); err == nil {
		s.Close()
		t.Fatalf("expected OOM for 1024B limit")
	} else {
		var le *LuaError
		if !errors.As(err, &le) || le.Kind() != ErrorMemory {
			t.Fatalf("expected ErrorMemory, got %v", err)
		}
	}

	// Custom MemoryResource must account all blocks including frozen string arena and free all on Close.
	res := &trackingMemRes{}
	s, err := NewOneShotStateWithLibs(LibAll, true, 0, res)
	if err != nil {
		t.Fatalf("NewOneShotStateWithLibs with MemoryResource: %v", err)
	}
	if res.allocs.Load() == 0 || res.live.Load() <= 0 {
		s.Close()
		t.Fatalf("expected non-zero MemoryResource usage: allocs=%d live=%d", res.allocs.Load(), res.live.Load())
	}
	fn, err := s.LoadChunk([]byte(`local t = {}; for i=1,100 do t[i] = "str_"..i end; return #t`), "=res", LoadOptions{})
	if err != nil {
		s.Close()
		t.Fatalf("LoadChunk: %v", err)
	}
	v, err := s.CallProtected1(fn, NilValue())
	if err != nil || v.Int() != 100 {
		s.Close()
		t.Fatalf("got (%v, %v), want (100, nil)", v, err)
	}
	s.Close()
	if got := res.live.Load(); got != 0 {
		t.Fatalf("MemoryResource leaked %d bytes after Close (allocs=%d frees=%d)", got, res.allocs.Load(), res.frees.Load())
	}
}

func TestOneShotStateFinalizerAndDynamicStringGC(t *testing.T) {
	s, err := NewOneShotStateWithLibs(LibAll, true, 0, nil)
	if err != nil {
		t.Fatalf("NewOneShotStateWithLibs: %v", err)
	}
	fn, err := s.LoadChunk([]byte(`
local hits = 0
local o = setmetatable({}, {__gc = function() hits = hits + 1 end})
do
  local c <close> = setmetatable({}, {__close = function() hits = hits + 10 end})
end
for i = 1, 200 do local _ = "tmp_key_" .. i end
o = nil
collectgarbage("collect")
collectgarbage("collect")
return hits
`), "=fin2", LoadOptions{})
	if err != nil {
		s.Close()
		t.Fatalf("LoadChunk: %v", err)
	}
	v, err := s.CallProtected1(fn, NilValue())
	if err != nil || v.Int() != 11 {
		s.Close()
		t.Fatalf("got (%v, %v), want (11, nil)", v, err)
	}
	s.Close()
}

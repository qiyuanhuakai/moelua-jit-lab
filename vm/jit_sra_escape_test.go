//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func runPUCSRA(t *testing.T, src string) (string, bool) {
	t.Helper()
	luaExe := `D:\moeluajitlab\work35\lua55.exe`
	if _, err := os.Stat(luaExe); err != nil {
		return "", false
	}
	cmd := exec.Command(luaExe, "-e", "print((function()\n"+src+"\nend)())")
	b, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("lua55 failed: %v\n%s", err, string(b))
	}
	return strings.TrimRight(string(b), "\r\n"), true
}

func TestJITSRAAndPreShapeParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "sra_1_2_field_overwrite_and_alg_neutrality",
			src: `
local function run(n)
  local si = 0
  local sf = 0.0
  for i = 1, n do
    local p = { x = i, y = i * 0.5 }
    p.x = p.x + 3
    si = si + p.x
    sf = sf + p.y
  end
  return si, sf
end
local a, b = run(500)
local c, d = run(500)
return a .. "," .. string.format("%.1f", b) .. "," .. c .. "," .. string.format("%.1f", d)
`,
		},
		{
			name: "sra_identity_eq_must_not_eliminate",
			src: `
local function run()
  local same = 0
  local diff = 0
  local prev = nil
  for i = 1, 200 do
    local p = { x = i, y = 1 }
    if p == p then same = same + 1 end
    if prev ~= p then diff = diff + 1 end
    prev = p
  end
  return same .. "," .. diff
end
return run()
`,
		},
		{
			name: "sra_escape_to_array_and_liveout",
			src: `
local function run()
  local arr = {}
  local last = nil
  for i = 1, 200 do
    local p = { x = i, y = i * 2 }
    arr[i] = p
    last = p
  end
  local s = 0
  for i = 1, 200 do s = s + arr[i].x + arr[i].y end
  return s .. "," .. last.x .. "," .. last.y
end
return run()
`,
		},
		{
			name: "preshape_5_to_8_fields_and_gc_and_nil",
			src: `
local function make8(i, opt)
  return {
    f1 = i,
    f2 = i + 1,
    f3 = i * 0.5,
    f4 = "s" .. (i % 5),
    f5 = opt,
    f6 = (i % 2) == 0,
    f7 = i - 3,
    f8 = { v = i },
  }
end
collectgarbage("collect")
local keep = {}
for i = 1, 300 do
  if i % 7 == 0 then collectgarbage("step", 4) end
  local opt = (i % 10 == 0) and nil or (i * 10)
  keep[i] = make8(i, opt)
end
collectgarbage("collect")
local si, nils, trues, vs = 0, 0, 0, 0
for i = 1, 300 do
  local o = keep[i]
  si = si + o.f1 + o.f2 + o.f7
  if o.f5 == nil then nils = nils + 1 else si = si + o.f5 end
  if o.f6 then trues = trues + 1 end
  vs = vs + o.f8.v
end
return si .. "," .. nils .. "," .. trues .. "," .. vs .. "," .. keep[1].f4 .. "," .. keep[7].f4
`,
		},
		{
			name: "preshape_self_ref_fallback",
			src: `
local function make5(i)
  local o = { a = i, b = i + 1, c = i + 2, d = i + 3, e = i + 4 }
  o.self = o
  return o
end
local s = 0
for i = 1, 100 do
  local x = make5(i)
  if x.self == x then s = s + x.a + x.e end
end
return tostring(s)
`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, err := compiler.Compile(tc.name+".lua", tc.src)
			if err != nil {
				t.Fatalf("compile: %v", err)
			}
			run := func(jit bool, flags ir.AlgFlags) string {
				s := NewState()
				defer s.Close()
				s.SetJITEnabled(jit)
				if jit {
					s.SetJITAlgFlags(flags)
				}
				if err := s.OpenLibs(LibAll); err != nil {
					t.Fatalf("OpenLibs: %v", err)
				}
				cl, err := s.loadProto(p, false, NilValue(), false)
				if err != nil {
					t.Fatalf("loadProto: %v", err)
				}
				res, err := s.Call(ClosureValue(cl))
				if err != nil {
					t.Fatalf("Call(jit=%v, flags=%v): %v", jit, flags, err)
				}
				return s.strVal(res[0])
			}
			want := run(false, 0)
			gotDefault := run(true, ir.AlgDefault)
			gotOff := run(true, 0)
			if gotDefault != want || gotOff != want {
				t.Fatalf("mismatch:\n  interp: %q\n  algDef: %q\n  algOff: %q", want, gotDefault, gotOff)
			}
			if puc, ok := runPUCSRA(t, tc.src); ok && gotDefault != puc {
				t.Fatalf("PUC 5.5.1 mismatch:\n  jit: %q\n  puc: %q", gotDefault, puc)
			}
		})
	}
}

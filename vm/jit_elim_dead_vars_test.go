package vm

import "testing"

func TestJITElimDeadLoopVarsParity(t *testing.T) {
	if !JITSupported() {
		t.Skip("JIT not supported")
	}

	cases := []struct {
		name string
		src  string
		want string
	}{
		{
			name: "prefix_sum_store_and_self_update",
			src: `
local function f()
  local counts = {}
  for p = 1, 3 do
    local c = {}
    for d = 1, 2048 do c[d] = 1 end
    counts[p] = c
  end
  local out = {}
  for p = 1, 3 do
    local c = counts[p]
    local pos = 1
    for d = 1, 2048 do
      local cnt = c[d]
      c[d] = pos
      pos = pos + cnt
    end
    out[p] = c[2048]
  end
  return out[1], out[2], out[3]
end
local a, b, c
for i = 1, 50 do a, b, c = f() end
return string.format("%d %d %d", a, b, c)
`,
			want: "2048 2048 2048",
		},
		{
			name: "round_key_stride_load_and_self_update",
			src: `
local te0, te1, te2, te3, rk = {}, {}, {}, {}, {}
for i = 1, 256 do
  te0[i] = (i * 0x01030507) & 0xFFFFFFFF
  te1[i] = (i * 0x07050301) & 0xFFFFFFFF
  te2[i] = (i * 0x02040608) & 0xFFFFFFFF
  te3[i] = (i * 0x08060402) & 0xFFFFFFFF
end
for i = 1, 60 do rk[i] = (i * 0x01020304) & 0xFFFFFFFF end
local function enc(s0, s1, s2, s3)
  local r = 5
  for _ = 1, 13 do
    local t0 = te0[(s0 >> 24) + 1] ~ te1[((s1 >> 16) & 255) + 1] ~ te2[((s2 >> 8) & 255) + 1] ~ te3[(s3 & 255) + 1] ~ rk[r]
    local t1 = te0[(s1 >> 24) + 1] ~ te1[((s2 >> 16) & 255) + 1] ~ te2[((s3 >> 8) & 255) + 1] ~ te3[(s0 & 255) + 1] ~ rk[r + 1]
    local t2 = te0[(s2 >> 24) + 1] ~ te1[((s3 >> 16) & 255) + 1] ~ te2[((s0 >> 8) & 255) + 1] ~ te3[(s1 & 255) + 1] ~ rk[r + 2]
    local t3 = te0[(s3 >> 24) + 1] ~ te1[((s0 >> 16) & 255) + 1] ~ te2[((s1 >> 8) & 255) + 1] ~ te3[(s2 & 255) + 1] ~ rk[r + 3]
    s0, s1, s2, s3 = t0, t1, t2, t3
    r = r + 4
  end
  return s0, s1, s2, s3
end
local a, b, c, d
for i = 1, 50 do a, b, c, d = enc(0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00) end
return string.format("%08x %08x %08x %08x", a, b, c, d)
`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runOne := func(useJIT bool) string {
				s := NewTestState()
				defer s.Close()
				s.SetJITEnabled(useJIT)
				cl, err := s.LoadChunk([]byte(tc.src), "="+tc.name)
				if err != nil {
					t.Fatal(err)
				}
				res, err := s.Call(cl)
				if err != nil {
					t.Fatal(err)
				}
				if len(res) != 1 || !res[0].IsString() {
					t.Fatalf("unexpected result: %v", res)
				}
				return s.StringData(s.AsString(res[0]))
			}
			gotInterp := runOne(false)
			gotJIT := runOne(true)
			if tc.want != "" && gotInterp != tc.want {
				t.Fatalf("interp = %q, want %q", gotInterp, tc.want)
			}
			if gotJIT != gotInterp {
				t.Fatalf("JIT mismatch: jit=%q interp=%q", gotJIT, gotInterp)
			}
		})
	}
}

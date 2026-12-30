//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os/exec"
	"strings"
	"testing"
)

func TestJITNestedUniformShapeNBodyParity(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "nested_nbody_uniform_float_structs",
			src: `
local sqrt = math.sqrt
local function makeBodies()
  return {
    {x=0.0, y=0.0, z=0.0, vx=0.0, vy=0.0, vz=0.0, mass=39.478417604357432},
    {x=4.8414, y=-1.1603, z=-0.1036, vx=0.6063, vy=2.8119, vz=-0.0252, mass=0.03769},
    {x=8.3433, y=4.1247, z=-0.4035, vx=-1.0107, vy=1.8256, vz=0.0084, mass=0.01128},
    {x=12.8943, y=-15.1111, z=-0.2233, vx=1.0827, vy=0.8687, vz=-0.0108, mass=0.00172},
    {x=15.3796, y=-25.9193, z=0.1792, vx=0.9790, vy=0.5946, vz=-0.0347, mass=0.00203},
  }
end
local function advance(bodies, nbody, dt)
  for i = 1, nbody do
    local bi = bodies[i]
    local bix, biy, biz = bi.x, bi.y, bi.z
    local bivx, bivy, bivz, bimass = bi.vx, bi.vy, bi.vz, bi.mass
    for j = i + 1, nbody do
      local bj = bodies[j]
      local dx, dy, dz = bix - bj.x, biy - bj.y, biz - bj.z
      local distance = sqrt(dx * dx + dy * dy + dz * dz)
      local mag = dt / (distance * distance * distance)
      local bim, bjm = bimass * mag, bj.mass * mag
      bivx = bivx - (dx * bjm)
      bivy = bivy - (dy * bjm)
      bivz = bivz - (dz * bjm)
      bj.vx = bj.vx + (dx * bim)
      bj.vy = bj.vy + (dy * bim)
      bj.vz = bj.vz + (dz * bim)
    end
    bi.vx = bivx
    bi.vy = bivy
    bi.vz = bivz
  end
  for i = 1, nbody do
    local bi = bodies[i]
    bi.x = bi.x + (dt * bi.vx)
    bi.y = bi.y + (dt * bi.vy)
    bi.z = bi.z + (dt * bi.vz)
  end
end
local bs = makeBodies()
for _ = 1, 2000 do advance(bs, #bs, 0.01) end
return string.format("%.15g,%.15g,%.15g,%.15g", bs[1].vx, bs[2].x, bs[3].y, bs[5].vz)`,
		},
		{
			name: "wrong_shape_and_metatable_and_int_field_fallback",
			src: `
local sqrt = math.sqrt
local function step(bodies, nbody, dt)
  for i = 1, nbody do
    local bi = bodies[i]
    local bix, biy = bi.x, bi.y
    local bivx = bi.vx
    for j = i + 1, nbody do
      local bj = bodies[j]
      local dx, dy = bix - bj.x, biy - bj.y
      local d = sqrt(dx * dx + dy * dy + 1.0)
      bivx = bivx - dx * dt / d
      bj.vx = bj.vx + dx * dt / d
    end
    bi.vx = bivx
  end
end
local ok1 = { {x=1.0, y=2.0, vx=0.0}, {x=3.0, y=4.0, vx=0.0}, {x=5.0, y=6.0, vx=0.0} }
for _ = 1, 300 do step(ok1, 3, 0.01) end
-- Wrong shape on element 3
local ws = { {x=1.0, y=2.0, vx=0.0}, {x=3.0, y=4.0, vx=0.0}, {y=6.0, x=5.0, vx=0.0} }
for _ = 1, 300 do step(ws, 3, 0.01) end
-- Int field on element 2
local inf = { {x=1.0, y=2.0, vx=0.0}, {x=3, y=4.0, vx=0.0}, {x=5.0, y=6.0, vx=0.0} }
for _ = 1, 300 do step(inf, 3, 0.01) end
-- Metatable on element 3
local hits = 0
local mt = { __index = function() return 0.0 end, __newindex = function(t, k, v) hits = hits + 1; rawset(t, k, v) end }
local mm = { {x=1.0, y=2.0, vx=0.0}, {x=3.0, y=4.0, vx=0.0}, setmetatable({x=5.0, y=6.0}, mt) }
step(mm, 3, 0.01)
return string.format("%.15g|%.15g|%.15g|%d", ok1[1].vx, ws[1].vx, inf[1].vx, hits)`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			runLua3Way(t, tc.name, tc.src)
			if lua55 := `D:\moeluajitlab\work35\lua55.exe`; fileExists(lua55) {
				wantOut, err := exec.Command(lua55, "-e", "print((function()\n"+tc.src+"\nend)())").CombinedOutput()
				if err != nil {
					t.Fatalf("%s lua55 failed: %v\n%s", tc.name, err, string(wantOut))
				}
				got, err := runLuaProgram(t, tc.src, true)
				if err != nil {
					t.Fatalf("%s jit failed: %v", tc.name, err)
				}
				if strings.TrimSpace(got) != strings.TrimSpace(string(wantOut)) {
					t.Fatalf("%s PUC mismatch:\ngot:  %q\nwant: %q", tc.name, strings.TrimSpace(got), strings.TrimSpace(string(wantOut)))
				}
			}
		})
	}
}

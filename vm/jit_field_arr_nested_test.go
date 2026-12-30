package vm

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestJITFieldArrNestedParity(t *testing.T) {
	src := `
local function makeSys()
	local sys = {
		bodies = {
			{x=0.0, y=0.0, z=0.0, vx=0.1, vy=0.2, vz=0.3, mass=1.0},
			{x=1.0, y=2.0, z=-1.0, vx=-0.1, vy=0.05, vz=0.0, mass=2.5},
			{x=-2.0, y=0.5, z=1.5, vx=0.0, vy=-0.1, vz=0.2, mass=0.75},
			{x=0.5, y=-1.5, z=2.0, vx=0.2, vy=0.1, vz=-0.15, mass=1.25},
		}
	}
	function sys:step(dt)
		for i = 1, #self.bodies do
			local bi = self.bodies[i]
			for j = i + 1, #self.bodies do
				local bj = self.bodies[j]
				local dx = bi.x - bj.x
				local dy = bi.y - bj.y
				local dz = bi.z - bj.z
				local d2 = dx*dx + dy*dy + dz*dz + 1.0
				local mag = dt / (d2 * math.sqrt(d2))
				bi.vx = bi.vx - dx * bj.mass * mag
				bi.vy = bi.vy - dy * bj.mass * mag
				bi.vz = bi.vz - dz * bj.mass * mag
				bj.vx = bj.vx + dx * bi.mass * mag
				bj.vy = bj.vy + dy * bi.mass * mag
				bj.vz = bj.vz + dz * bi.mass * mag
			end
		end
	end
	return sys
end

local out = {}
-- 1. Steady-state hot loop (triggers Tier-2 OpGuardArrUniformShape on self.bodies).
local s1 = makeSys()
for k = 1, 200 do s1:step(0.01) end
out[#out+1] = string.format("%.14g,%.14g,%.14g", s1.bodies[1].vx, s1.bodies[2].vy, s1.bodies[4].vz)

-- 2. Shape drift: replace an element with a different-shape table mid-run.
local s2 = makeSys()
for k = 1, 100 do s2:step(0.01) end
s2.bodies[3] = {extra=1, x=-2.0, y=0.5, z=1.5, vx=0.0, vy=-0.1, vz=0.2, mass=0.75}
for k = 1, 50 do s2:step(0.01) end
out[#out+1] = string.format("%.14g,%.14g", s2.bodies[1].vx, s2.bodies[3].vz)

-- 3. Field replacement with smaller array.
local s3 = makeSys()
for k = 1, 100 do s3:step(0.01) end
s3.bodies = {
	{x=0.0, y=0.0, z=0.0, vx=0.0, vy=0.0, vz=0.0, mass=1.0},
	{x=1.0, y=0.0, z=0.0, vx=0.0, vy=0.0, vz=0.0, mass=2.0},
}
for k = 1, 20 do s3:step(0.01) end
out[#out+1] = string.format("%.14g,%.14g", s3.bodies[1].vx, s3.bodies[2].vx)

-- 4. Metatable __len on self.bodies.
local s4 = makeSys()
for k = 1, 100 do s4:step(0.01) end
setmetatable(s4.bodies, { __len = function() return 2 end })
for k = 1, 10 do s4:step(0.01) end
out[#out+1] = string.format("%.14g,%.14g", s4.bodies[1].vx, s4.bodies[3].vx)

-- 5. Hole in self.bodies (tblFlagMayHaveNil fallback in preheader OpLenTable).
local s5 = makeSys()
for k = 1, 100 do s5:step(0.01) end
s5.bodies[4] = nil
for k = 1, 10 do s5:step(0.01) end
out[#out+1] = string.format("%.14g,%.14g", s5.bodies[1].vx, s5.bodies[2].vx)

-- 6. Same-shape self alias: guard must NOT assume self != bodies[j] when shapes match.
local s6 = { bodies = {}, x = 0.0, y = 0.0, z = 0.0 }
s6.bodies[1] = { x = 1.0, y = 2.0, z = 3.0 }
s6.bodies[2] = { x = 4.0, y = 5.0, z = 6.0 }
local function selfAlias(self)
	for i = 1, #self.bodies do
		local b = self.bodies[i]
		b.x = b.x + 0.5
		self.y = self.y + b.y
	end
end
for k = 1, 100 do selfAlias(s6) end
out[#out+1] = string.format("%.14g,%.14g", s6.y, s6.bodies[1].x)

return table.concat(out, "|")
`
	// Run with JIT enabled.
	sJIT, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sJIT.Close()
	sJIT.SetJITEnabled(true)
	clJIT, err := sJIT.loadChunkString(src, "=field_arr_nested", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	resJIT, err := sJIT.Call(clJIT)
	if err != nil {
		t.Fatal(err)
	}
	gotJIT := sJIT.FormatValue(resJIT[0])

	// Run with JIT disabled (interpreter).
	sInterp, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sInterp.Close()
	sInterp.SetJITEnabled(false)
	clInterp, err := sInterp.loadChunkString(src, "=field_arr_nested", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	resInterp, err := sInterp.Call(clInterp)
	if err != nil {
		t.Fatal(err)
	}
	gotInterp := sInterp.FormatValue(resInterp[0])

	if gotJIT != gotInterp {
		t.Fatalf("JIT/interp mismatch:\n  JIT:    %s\n  interp: %s", gotJIT, gotInterp)
	}

	// Cross-check against PUC Lua 5.5.1 if available.
	luaPath := `D:\moeluajitlab\work35\lua55.exe`
	if _, err := os.Stat(luaPath); err == nil {
		tmp := filepath.Join(t.TempDir(), "t.lua")
		if err := os.WriteFile(tmp, []byte("print((function()\n"+src+"\nend)())\n"), 0644); err != nil {
			t.Fatal(err)
		}
		out, err := exec.Command(luaPath, tmp).Output()
		if err != nil {
			t.Fatalf("lua55 failed: %v", err)
		}
		want := strings.TrimSpace(string(out))
		if gotJIT != want {
			t.Fatalf("JIT/PUC5.5.1 mismatch:\n  JIT:  %s\n  PUC:  %s", gotJIT, want)
		}
		t.Logf("PUC5.5.1 parity PASS: %s", gotJIT)
	} else {
		fmt.Printf("skipping PUC check (%s not found)\n", luaPath)
	}
}

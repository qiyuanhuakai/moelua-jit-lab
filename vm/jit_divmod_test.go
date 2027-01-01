//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import "testing"

func TestJITIntegerDivModRecovery(t *testing.T) {
	runLua3Way(t, "divmod", `
local function fold(start)
  local s=0
  for i=1,20000 do
    local x=start+i
    s=s*31+(x%-37)*5+x//-37+x//97-(x%97)*3
  end
  return s
end
print(fold(-10000),fold(math.maxinteger-10000),fold(math.mininteger))
local function dynamic(d)
  local s=0
  for i=1,20000 do
    local v=d-i
    s=s+i%v+i//v
  end
  return s
end
local ok,err=pcall(dynamic,15000)
print(ok,err)
`)
}

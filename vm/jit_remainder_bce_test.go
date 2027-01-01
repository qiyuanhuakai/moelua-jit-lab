//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import "testing"

func TestJITRemainderGuardFallback(t *testing.T) {
	runLua3Way(t, "remainder", `
local function fold(a,x)
  local s=0
  for i=1,20000 do
    local k=i
    if i&1==0 then k=x+1 end
    s=s+a[(-i)%257+1]+k
  end
  return s
end
local a={}
for i=1,257 do a[i]=i end
print(fold(a,13),fold(a,0.25))
a[257]=nil
local hits=0
setmetatable(a,{__index=function(_,k) hits=hits+1; return k*2 end})
local x=setmetatable({},{__add=function() hits=hits+1; return 7 end})
print(fold(a,13),fold(a,x),hits)
`)
}

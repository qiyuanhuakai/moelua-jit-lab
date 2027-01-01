//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import "testing"

func TestJITCallbackArgumentRecovery(t *testing.T) {
	runLua3Way(t, "callback-argument-recovery", `
local function traverse(a,n,f)
  for i=1,n do f((a[i]-i)*3) end
end
local function counter(s)
  return function(x) s=s+x end, function() return s end
end
local visit,get=counter(0)
local a={}
for i=1,20000 do a[i]=i+2 end
traverse(a,20000,visit)
local hits=0
local mt={__sub=function(_,i) hits=hits+1; return i end}
a[12000]=setmetatable({},mt)
traverse(a,20000,visit)
print(get(),hits)
mt.__sub=function() hits=hits+1; error("stop before callback") end
local ok=pcall(traverse,a,20000,visit)
print(ok,get(),hits)
`)
}

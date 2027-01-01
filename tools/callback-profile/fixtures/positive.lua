local V = {}
function V:apply(fn)
 for i=self.begin,self.finish-1 do fn(self.data[i]) end
end
local t=setmetatable({begin=1,finish=1,data={7}},{__index=V})
local n=0
for i=1,128 do
 t.finish = 1 + (i % 2)
 t:apply(function(x) n=n+x end)
end
return n

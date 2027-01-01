local V = {}
function V:walk(f)
  for i=self.first,self.last do f(self.data[i]) end
end
local reads=0
local o=setmetatable({first=1,data={}},{__index=function(_,k)
  if k=="last" then reads=reads+1;return 0 end
  return V[k]
end})
for i=1,64 do o:walk(function() error("empty") end) end
return reads

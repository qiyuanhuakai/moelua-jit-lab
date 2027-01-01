local V = {}
function V:walk(f)
  self.saved=f
  for i=self.first,self.last do f(self.data[i]) end
end
local o=setmetatable({first=1,last=0,data={}},{__index=V})
for i=1,64 do o:walk(function() return i end) end
return o.saved()

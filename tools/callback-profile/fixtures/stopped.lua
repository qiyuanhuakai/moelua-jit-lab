local V = {}
function V:walk(f)
  for i=self.first,self.last do f(self.data[i]) end
end
local o=setmetatable({first=1,last=0,data={}},{__index=V})
collectgarbage('stop')
for i=1,64 do o:walk(function() error("empty") end) end
collectgarbage('restart')
return "ok"

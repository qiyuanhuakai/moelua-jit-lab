local o={start=2,stop=1,arr={}}
function o:walk(f)
  for i=self.start,self.stop do f(self.arr[i]) end
end
local count=0
for i=1,64 do
  if i==33 then o.walk=function(self,f) f() end end
  o:walk(function() count=count+1 end)
end
return count

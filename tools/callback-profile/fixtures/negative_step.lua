local o={start=0,stop=-1,arr={[0]=1}}
function o:walk(f)
  for i=self.start,self.stop,-1 do f(self.arr[i]) end
end
local count=0
for i=1,64 do
  o.stop=i%2*2-1
  o:walk(function() count=count+1 end)
end
return count

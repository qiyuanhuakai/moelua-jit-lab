local o={lo=math.mininteger,hi=math.mininteger,arr={}}
function o:walk(f)
  for i=self.lo,self.hi-1 do f(self.arr[i]) end
end
-- The upper bound wraps to math.maxinteger: use lo=maxinteger for one live iteration.
o.lo=math.maxinteger
local count=0
for i=1,64 do o:walk(function() count=count+1 end) end
return count

local n = 0
local run = 0
local file=assert(io.open("frames.dat","wb"))
local cache={}
local function dump()
 local a=emu.getScreenBuffer()
 for i=1,#a do
   local k=a[i]
   if not cache[k] then cache[k]=string.pack("<I4",k & 0xffffff):sub(1,3) end
   a[i]=cache[k]
 end
 file:write(string.pack("<I4",n),table.concat(a))
end
emu.addEventCallback(function()
 local t=n-600
 local cycle=({56,63,51,74,48,67,59,81,64,71,52,61})[run%12+1]
 local back=t>395 and (t+run*43)%270<40+run*4
 local jump=(t+run*13)%cycle
 emu.setInput({start=n<600 and n%80<6,
   a=n<600 and n%80==40 or t>=0 and jump<cycle*0.72,
   b=t>=0 and (t+run*7)%70<50,
   left=back,right=t>=0 and not back},0)
end,emu.eventType.inputPolled)
emu.addEventCallback(function()
 n=n+1
 if n>=590 and n%2==0 then dump() end
 if n>=1610 then file:close() emu.stop(0) end
end,emu.eventType.endFrame)

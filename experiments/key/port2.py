v=open('bill_mine_v1.py').read(); s=open('bill_live.py').read()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
part=v[v.index("def likeness("):v.index("def overhead(")]
rep("def overhead(photo, H):",part+"def overhead(photo, H):")
rep('''    lost = None
    def click''','''    lost = None
    outline = None
    count = 0
    def click''')
rep("nonlocal saved, lost, anchor\n","nonlocal saved, lost, anchor, outline\n")
a="            anchor = remember(extract(photo), result[0], clicks, photo.shape)\n"
rep(a,a+"            outline = learn(photo, result[0], clicks)\n")
a="                    tracked = reacquire(source[2], boxes, clicks)\n"
rep(a,a+'''                # Every third frame is enough, but always check a line that claims to be back.
                count += 1
                if outline and (count % 3 == 0 or lost and tracked):
                    tracked = recheck(outline, photo, result[0], tracked)
''')
rep("            anchor = saved = lost = None\n","            anchor = outline = saved = lost = None\n")
open('bill_final.py','w').write(s)

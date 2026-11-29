from PIL import Image, ImageDraw, ImageFont
S=2.5  # device scale
def crop(f, x0,y0,x1,y1): return Image.open(f).convert('RGB').crop((int(x0*S),int(y0*S),int(x1*S),int(y1*S)))
A=crop('/tmp/shots/A_full.png',330,0,910,445)
B=crop('/tmp/shots/B_full.png',0,405,1240,850)
C=crop('/tmp/shots/C_panel.png',0,478,360,1076)
D=crop('/tmp/shots/D_panel.png',0,0,360,598)
E=crop('/tmp/shots/E_panel.png',0,0,360,598)
F=crop('/tmp/shots/F_panel.png',0,0,360,598)
bold=ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-Bold.otf', 64)
reg=ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-SemiBold.otf', 50)
G=40; HEAD=110; BORDER=6
W = A.width + B.width + G           # row width (pixels, before borders)
k2 = (W - 3*G) / (4*C.width)        # scale of row-2 panels
row2=[im.resize((int(im.width*k2), int(im.height*k2)), Image.LANCZOS) for im in (C,D,E,F)]
H1=A.height; H2=row2[0].height
OUT=Image.new('RGB',(W+2*G, G+HEAD+H1+G+HEAD+H2+G),'white')
d=ImageDraw.Draw(OUT)
def place(im,x,y,letter,title):
    d.rounded_rectangle((x-BORDER,y-BORDER,x+im.width+BORDER,y+im.height+BORDER),radius=14,outline='black',width=BORDER)
    OUT.paste(im,(x,y))
    cx,cy=x+40,y-HEAD+48
    d.ellipse((cx-36,cy-36,cx+36,cy+36),fill=(30,64,175))
    d.text((cx,cy),letter,font=bold,fill='white',anchor='mm')
    d.text((cx+60,cy),title,font=reg,fill='black',anchor='lm')
y1=G+HEAD
place(A,G,y1,'A','Search "causal discovery"')
place(B,G+A.width+G,y1,'B','Click topic #10290: the map zooms into its branch')
y2=y1+H1+G+HEAD; x=G
titles=['Path from the root','All 18 scores','The 32 papers','Topic Compass']
for im,l,t in zip(row2,'CDEF',titles):
    place(im,x,y2,l,t); x+=im.width+G
OUT.save('/home/claude/paper/roots/figures/fig_walkthrough.jpg',quality=92)
print(OUT.size)

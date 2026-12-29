"""Draw engineering traces with Pillow directly from the simulator's VCD."""
from pathlib import Path
from functools import lru_cache
import sys
from PIL import Image, ImageDraw, ImageFont
import waveform

S = 2
W = 1680
DARK, DIM, LIGHT = '#12263D', '#465F77', '#E0E8EF'
BLUE, ORANGE, PURPLE, TEAL = '#1163B7', '#B64810', '#6E46B7', '#007663'
MINT, PEACH = '#DDFAF1', '#FFF0D9'
L, R = 306, 1622


@lru_cache(None)
def font(px, bold=False):
    files = ['C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',
             '/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',
             '/System/Library/Fonts/PingFang.ttc']
    return ImageFont.truetype(next(x for x in files if Path(x).exists()),px*S)


class Canvas:
    def __init__(self,h):
        self.h=h
        self.im=Image.new('RGB',(W*S,h*S),'white')
        self.draw=ImageDraw.Draw(self.im)

    def rect(self, box, color):
        self.draw.rectangle(tuple(round(p*S) for p in box),fill=color)

    def line(self, points, color=LIGHT, width=1):
        self.draw.line([(round(x*S),round(y*S)) for x,y in points], fill=color, width=round(S*width))

    def text(self,x,y,text,px=22,color=DARK,bold=False,anchor='lm'):
        self.draw.text((round(x*S),round(y*S)),str(text),font=font(px,bold),anchor=anchor,fill=color)

    def title(self,title,subtitle,stats):
        self.rect((0,0,W,126),'#F3F7FA')
        self.rect((0,0,10,126),TEAL)
        self.text(49,43,title,36,DARK,True)
        self.text(50,91,subtitle,21,DIM)
        for j,(name,number) in enumerate(stats):
            x = 1025 + j*237
            self.line([(x-114,28),(x-114,101)],'#CCD9E4',2)
            self.text(x,43,number,34,TEAL if j==0 else DARK,True,'mm')
            self.text(x,90,name,20,DIM,False,'mm')

    def label(self,y,cn,en,col):
        self.rect((43,y-11,48,y+11),col)
        self.text(61,y-1,cn,22,DARK,True)
        self.text(L-23,y-1,en,17,DIM,False,'rm')

    def digital(self,y,points,col,height=25):
        path=[]
        for (a,level),(b,_) in zip(points,points[1:]):
            if level:
                tint = {TEAL:'#B5EBDC',BLUE:'#D3E8FF',ORANGE:'#FFDABB',
                        PURPLE:'#E6DDFE', DARK:'#CEDAE6',DIM:'#EEF3F7'}[col]
                self.rect((a,y-height/2,b,y+height/2),tint)
            yp=y+height/2-(height if level else 0)
            path.extend([(a,yp),(b,yp)])
        self.line(path,col,2.7)

    def save(self,path):
        self.im.resize((W,self.h),Image.Resampling.LANCZOS).save(path)


def overview(rows,m,path):
    phases=m['windows']
    network=m.get('name','30-30-10-2').replace('-',' → ')
    ov=phases['both']
    n=ov[1]-ov[0]+1

    signals=[('接收样本','accept',DARK),('首层前向','f1',BLUE),('中层前向','f2',BLUE),
             ('末层前向','f3',BLUE),('输出分数','score_v',BLUE),
             ('末层误差','d3',ORANGE),('中层误差','d2',ORANGE),('首层误差','d1',ORANGE),
             ('末层写回','w3',PURPLE),('中层写回','w2',PURPLE),('首层写回','w1',PURPLE),
             ('训练完成','done',TEAL)]
    signals=[s for s in signals if s[1] in phases or s[1] in ('accept','done')]
    left, right = -1,m['latency']+8
    x=lambda i: L+(i-left)/(right-left)*(R-L)
    top,step=221,55
    base=top+step*len(signals)
    c=Canvas(base+89)
    c.title('C 版  ·  MSDF 全链路训练',network+'     /     第一张与第二张样本     /     仿真时钟 10 ns',
            [('连续启动间隔',str(m['interval'])+' 拍'),('单张训练用时',str(m['latency'])+' 拍'),('跨样本并行',str(n)+' 拍')])
    data={row['cycle']:row for row in rows}
    c.rect((x(phases['d3'][0]),top,x(phases['score_v'][1]+1),base),PEACH)
    c.rect((x(ov[0]),top,x(ov[1]+1),base),MINT)
    for i in range(left,right+1):
        c.line([(x(i),top),(x(i),base)],'#DBE3EB' if i%5==0 else '#EFF3F7',1)
        if i%5==0:
            c.text(x(i),199,i,18,DIM,False,'mm')
    c.text(44,197,'相对拍号',20,DIM,True)
    c.text(x(0),155,'第 0 拍接收第一张',21,DARK,True)
    c.text(x(phases['d3'][0]+2),155,'输出与反传并行 4 拍',22,ORANGE,True,'mm')
    c.text(x(ov[0]+n/2),155,'第一张写回，第二张读取',22,TEAL,True,'mm')
    for j,(cn,pin,col) in enumerate(signals):
        y=top+step*(j+0.5)
        c.label(y,cn,pin,col)
        pts=[(x(i),data[i][pin]) for i in range(left,right+1)]
        c.digital(y,pts,col,29)
        if pin in phases:
            first,last=phases[pin]
            c.text((x(first)+x(last+1))/2,y+1,f'{first}–{last}',17,col,True,'mm')
            if pin=='f1':
                start2=m['first8_starts'][1]+first
                c.text(x(start2+4),y+1,f'{start2}–{start2+7}',17,BLUE,True,'mm')
        if pin in ('accept','done'):
            for i in range(left,right):
                if data[i][pin]:
                    c.text(x(i+1)+7,y,str(i),18,col,True)
        if pin in ('accept','score_v','d1','w1'):
            c.line([(40,y+step/2),(R,y+step/2)],'#D3DEE7')
    c.line([(38,base+6),(R,base+6)],LIGHT)
    c.text(43,base+44,'取自 full_train.vcd    ·    按上升沿采样，完成信号取该沿更新后的值。高电平内标出有效拍号。',21,DIM)
    c.text(R,base+44,'Icarus Verilog',19,DIM,False,'rm')
    c.save(path)


def closeup(events,m,path):
    c=Canvas(935)
    addr=m['probe'] if 'probe' in m else m['address923']
    address=addr.get('index',923)
    original=addr.get('before',addr.get('previous'))
    updated=waveform.number(addr['rails'])
    network=m.get('name','30-30-10-2')
    start=m['first8_starts'][1]
    stop=m['first8_done'][0]
    c.title(network+'  ·  新旧样本交接',f'原始跳变时刻     /     第一层地址 {address} 的偏置     /     位号 0 表示最高位',
            [('同时读写',f'{stop-start} 拍'),('第二张接收',f'第 {start} 拍'),('第一张完成',f'第 {stop} 拍')])
    t0,period=m['origin_ps'],m['period_ps']
    lo,hi=start-4,stop+5
    x=lambda i: L+(i-lo)/(hi-lo)*(R-L)
    subset=[((t-t0)/period,s) for t,s in events if lo*period+t0<=t<=hi*period+t0]
    assert subset[0][0]==lo and subset[-1][0]==hi
    top,step=236,57
    pins=[('时钟','clk',DIM),('接收第二张','accept',TEAL),
          ('第一张写回','w1',PURPLE),('写位号','write_idx',PURPLE),('写入数位','write_pair',PURPLE),
          ('第二张读取','f1',BLUE),('读位号','read_idx',BLUE),('读出数位','read_pair',BLUE),
          ('同时读写','both',TEAL),('第一张完成','done',DARK)]
    bottom=top+step*len(pins)
    c.text(45,158,'上升沿拍号',20,DIM,True)
    c.text(45,201,'仿真时间 / ns',19,DIM)
    c.rect((x(start),top,x(stop),bottom),MINT)
    for i in range(lo,hi+1):
        c.text(x(i),159,i,22,TEAL if start<=i<=stop else DARK,True,'mm')
        c.text(x(i),202,(t0+period*i)//1000,16,DIM,False,'mm')
        c.line([(x(i),top-11),(x(i),bottom)],'#AACFC4' if start<=i<=stop else LIGHT,1.4)
    for j,(cn,pin,col) in enumerate(pins):
        y=top+(j+0.5)*step
        c.label(y,cn,pin,col)
        if '_' not in pin:
            c.digital(y,[(x(t),s[pin]) for t,s in subset],col,27)
        else:
            en='w1' if pin.startswith('write') else 'f1'
            for i in range(lo,hi):
                values={state[pin] for t,state in subset if i<=t<i+1 and state[en]}
                if not values:
                    c.line([(x(i),y),(x(i+1),y)],'#B1C1CE',1.6)
                    continue
                assert len(values)==1
                val=values.pop()
                if pin.endswith('pair'):
                    val={0:'0',1:'−1',2:'+1'}[val]
                a,b=x(i),x(i+1)
                shape=[(a,y),(a+8,y-18),(b-8,y-18),(b,y),(b-8,y+18),(a+8,y+18),(a,y)]
                c.draw.polygon([(round(px*S),round(py*S)) for px,py in shape],
                               fill='#EEE8FD' if en=='w1' else '#E6F1FF')
                c.line(shape,col,2)
                c.text((a+b)/2,y-1,val,21,col,True,'mm')
        if j in (1,4,7):
            c.line([(40,y+step/2),(R,y+step/2)],'#D3DEE7')
    for i in [start,stop]:
        c.line([(x(i),top-10),(x(i),bottom)],TEAL,2)
    c.line([(42,bottom+10),(R,bottom+10)],LIGHT)
    terms=''.join((' + ' if d==2 else ' − ')+str(128>>i) for i,d in enumerate(addr['rails']) if d)
    terms=terms.removeprefix(' + ').strip() or '0'
    c.text(44,850,f'同一位先写后读，相隔 3 拍。第 {start+1} 拍读第 0 位时，上一张正在写第 3 位。',23,DARK,True)
    c.text(44,896,f'双轨按正轨减负轨显示。地址 {address} 原值为 {original}，写入和读出的 8 位均表示 {terms} = {updated}。',21,DIM)
    c.save(path)


if __name__ == '__main__':
    folder=Path(sys.argv[1] if len(sys.argv)>1 else 'build/full_chain')
    rows,events,measured=waveform.analyze(folder)
    overview(rows,measured,folder/'overview.png')
    closeup(events,measured,folder/'overlap.png')

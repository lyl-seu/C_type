"""Render the real first two samples on a common cycle axis, plus their details."""
import argparse
from pathlib import Path
from cases import NAMES, BUILD
from analyze import measure
from waveform import trace
from plot_wave import Canvas, BLUE, PURPLE, DARK, DIM, LIGHT, TEAL, MINT, R, L, overview, closeup


def compare(items,path):
    top,section=208,247
    bottom=top+len(items)*section
    c=Canvas(bottom+74)
    count=sum(m['samples'] for m,_ in items)
    pairs=sum(m['overlapping_pairs'] for m,_ in items)
    overlap=sum(m['overlap_cycles'] for m,_ in items)//pairs
    c.title('C 版  ·  三组全链路训练波形','同一拍号对齐     /     第一张在第 0 拍接收     /     仿真时钟 10 ns',
            [('测试样本',f'{count} 张'),('连续交接',f'{pairs} 次'),('每次同时读写',f'{overlap} 拍')])
    end=60
    x=lambda i: L+(i+1)/(end+1)*(R-L)
    c.text(42,160,'相对拍号',20,DIM,True)
    for i in range(0,end+1,5):
        c.text(x(i),160,str(i),19,DIM,False,'mm')
    pins=[('接收样本','accept',DARK),('首层读取','f1',BLUE),
          ('首层写回','w1',PURPLE),('训练完成','done',TEAL)]
    for k,(m,rows) in enumerate(items):
        times={r['cycle']:r for r in rows}
        y0=top+k*section
        y1=y0+section-26
        c.rect((40,y0-21,R,y0+23),'#F2F6FA')
        c.text(48,y0,m['name'],27,DARK,True)
        c.text(L,y0,f"每 {m['interval']} 拍接收一张",22,TEAL,True)
        c.text(L+330,y0,f"首张训练用时 {m['latency']} 拍",21,DIM)
        a,b=m['windows']['both']
        c.text(R-18,y0,f'第 {a}–{b} 拍同时读写',21,TEAL,True,'rm')
        c.rect((x(a),y0+24,x(b+1),y1),MINT)
        for i in range(-1,end+1):
            c.line([(x(i),y0+24),(x(i),y1)],'#D2DEE7' if i%5==0 else '#F0F3F7',1)
        for j,(cn,key,color) in enumerate(pins):
            y=y0+51+j*48
            c.label(y,cn,key,color)
            c.digital(y,[(x(t),times[t][key]) for t in range(-1,end+1)],color,26)
            if key in ('accept','done'):
                for t in range(end):
                    if times[t][key]:
                        c.text(x(t+1)+7,y,str(t),18,color,True)
            else:
                windows=[m['windows'][key]]
                if key=='f1':
                    windows.append([a,a+7])
                for i1,i2 in windows:
                    c.text(x((i1+i2+1)/2),y,f'{i1}–{i2}',17,color,True,'mm')
        c.line([(40,y1+1),(R,y1+1)],LIGHT)
    c.rect((45,bottom+13,72,bottom+40),MINT)
    c.text(88,bottom+25,'绿色区间内，上一张写回低位，下一张读取新高位。每个格子代表一个时钟周期。',21,DIM)
    c.text(R,bottom+25,'Icarus Verilog  /  VCD',19,DIM,False,'rm')
    c.save(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=BUILD)
    parser.add_argument('--name',choices=NAMES)
    args=parser.parse_args()
    charts=[]
    for name in [args.name] if args.name else NAMES:
        folder=args.out/name
        m=measure(name,folder)
        rows,events=trace(folder/'full_train.vcd')
        overview(rows,m,folder/'overview.png')
        closeup(events,m,folder/'overlap.png')
        charts.append((m,rows))
    if len(charts)==3:
        compare(charts,args.out/'compare.png')

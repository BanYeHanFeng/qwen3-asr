#!/usr/bin/env python3
"""Parse A-route op-batch dumps (bNNNN.bin + bNNNN.txt)."""
import struct, re, sys

def parse_bin(path):
    d=open(path,'rb').read()
    magic,ver,idx,nb,nt,no,res=struct.unpack_from('<IIQIIII',d,0)
    assert magic==0x48545042, hex(magic)
    off=32
    bufs=[]
    for i in range(nb):
        base,size,flags,fd=struct.unpack_from('<QQII',d,off); off+=24
        bufs.append(dict(base=base,size=size,flags=flags,fd=fd))
    tens=[]
    for i in range(nt):
        data,size,flags,ty,bi,ti=struct.unpack_from('<QIIIHH',d,off); off+=24
        ne=struct.unpack_from('<4I',d,off); off+=16
        nb_=struct.unpack_from('<4I',d,off); off+=16
        tens.append(dict(data=data,size=size,flags=flags,ty=ty,bi=bi,ne=ne,nb=nb_))
    ops=[]
    for i in range(no):
        opcode,flags=struct.unpack_from('<II',d,off); off+=8
        params=struct.unpack_from('<16i',d,off); off+=64
        kp=struct.unpack_from('<32i',d,off); off+=128
        src=struct.unpack_from('<10H',d,off); off+=20
        dst=struct.unpack_from('<4H',d,off); off+=8; off+=4
        ops.append(dict(opcode=opcode,flags=flags,params=params,kp=kp,src=src,dst=dst))
    return dict(idx=idx,bufs=bufs,tens=tens,ops=ops)

def parse_txt(path):
    names={}
    opnames={}
    for line in open(path).read().splitlines()[1:]:
        m=re.match(r'op (\d+) (.*?) opcode (\d+)', line)
        if not m: continue
        i=int(m.group(1)); opnames[i]=m.group(2)
        # split on ' src ' / ' dst '
        si=line.find(' src '); di=line.find(' dst ')
        for seg in (line[si+5:di], line[di+5:]):
            # tokens look like "12:name words until next ' <num>:'"
            for mm in re.finditer(r'(?:^| )(\d+):(.*?)(?= \d+:|$)', seg.strip()):
                names[int(mm.group(1))]=mm.group(2)
    return names, opnames

def load(b):
    return parse_bin(b+'.bin'), parse_txt(b+'.txt')

if __name__=='__main__':
    b=sys.argv[1]
    d,(names,opnames)=load(b)
    print('idx',d['idx'],'bufs',[(x['size'],x['flags'],x['fd']) for x in d['bufs']],'tens',len(d['tens']),'ops',len(d['ops']))
    for i,t in enumerate(d['tens']):
        print(f"t{i:3d} bi{t['bi']} off {t['data']:10d} ty{t['ty']} fl{t['flags']} sz{t['size']:9d} ne{t['ne']} nb{t['nb']} {names.get(i,'?')}")
    for i,o in enumerate(d['ops']):
        print(f"op{i:3d} {opnames.get(i,'')} c{o['opcode']} p{o['params'][:6]} src{[s for s in o['src'] if s!=0xffff]} dst{[x for x in o['dst'] if x!=0xffff]}")

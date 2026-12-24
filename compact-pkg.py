"""Recompress the CPIO stream of these two unsigned DrumAtlas packages, without extracting files."""
import collections
import concurrent.futures
import gzip
import hashlib
import json
import lzma
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET
import zlib

SOURCE = {
    'arm64':'ce6ca7d9daa128692e91a1d14a1e6bcbed6a9f85b8fa5a223279daaf68eaf211',
    'x86_64':'6ce04014035d8d9c9e20a8f14183b4019c73a25b8fe9c669965a8eec8a3a6324'
}
BLOCK = 16 * 1024**2
HEADER = struct.Struct('>4sHHQQI')
def sha(file):
    h=hashlib.sha256()
    with file.open('rb') as stream:
        for buf in iter(lambda:stream.read(4*1024**2),b''):h.update(buf)
    return h.hexdigest()

def toc(f):
    magic,h,v,n,plain,algorithm=HEADER.unpack(f.read(HEADER.size))
    assert (magic,h,v,algorithm)==(b'xar!',HEADER.size,1,1)
    packed=f.read(n)
    assert hashlib.sha1(packed).digest()==f.read(20)
    raw=zlib.decompress(packed)
    assert len(raw)==plain
    tree=ET.fromstring(raw)
    assert tree.find('.//signature') is None and tree.find('.//checksum').get('style')=='sha1'
    data={a.findtext('name'):a.find('data') for a in tree.findall('.//file') if a.find('data') is not None}
    assert set(data)=={'Payload','Distribution','PackageInfo','Bom','welcome.html'}
    return tree,h+n,data

def read_member(f,base,elem):
    f.seek(base+int(elem.findtext('offset')))
    b=f.read(int(elem.findtext('length')))
    assert hashlib.sha1(b).hexdigest()==elem.findtext('archived-checksum')
    return b

def encode(buf):
    # Four byte alignment improves locality for the large floating point tensors.
    # LZMA2 is lossless. Keep plain chunks if compression would increase the size.
    spec={'id':lzma.FILTER_LZMA2,'preset':3,'dict_size':BLOCK,'lc':0,'lp':2,'pb':2}
    data=lzma.compress(buf,format=lzma.FORMAT_XZ,check=lzma.CHECK_CRC32,filters=[spec])
    if len(data)>=len(buf):data=buf
    return struct.pack('>QQ',len(buf),len(data))+data

def compress(f,base,elem,out,workers):
    f.seek(base+int(elem.findtext('offset')))
    assert elem.find('encoding').get('style')=='application/octet-stream'
    class Payload:
        remaining=int(elem.findtext('length'))
        def read(self,n=-1):
            b=f.read(min(n,self.remaining) if n>=0 else self.remaining)
            self.remaining-=len(b)
            return b
    total=0
    digest=hashlib.sha256()
    packed=hashlib.sha1()
    def push(b):
        out.write(b)
        packed.update(b)
    push(struct.pack('>4sQ',b'pbzx',BLOCK))
    with gzip.GzipFile(fileobj=Payload()) as gz, concurrent.futures.ThreadPoolExecutor(workers) as pool:
        pending=collections.deque()
        while True:
            buf=gz.read(BLOCK)
            if not buf:break
            digest.update(buf)
            total+=len(buf)
            pending.append(pool.submit(encode,buf))
            if len(pending)>=workers+2:push(pending.popleft().result())
            if total%(32*BLOCK)==0:print('Read MiB',total//1048576,flush=True)
        for job in pending:push(job.result())
    for name in ('archived-checksum','extracted-checksum'):
        assert elem.find(name).get('style')=='sha1'
        elem.find(name).text=packed.hexdigest()
    elem.find('length').text=elem.find('size').text=str(out.tell())
    return total,digest.hexdigest()

def validate(pkg,old,expected):
    with pkg.open('rb') as f,old.open('rb') as g:
        tree,base,data=toc(f)
        _,prior,orig=toc(g)
        for name in data:
            if name!='Payload':
                assert read_member(g,prior,orig[name])==read_member(f,base,data[name])
        payload=data['Payload']
        pos=base+int(payload.findtext('offset'))
        end=pos+int(payload.findtext('length'))
        f.seek(pos)
        packed=hashlib.sha1()
        plain=hashlib.sha256()
        def take(n):
            b=f.read(n)
            assert len(b)==n
            packed.update(b)
            return b
        assert struct.unpack('>4sQ',take(12))==(b'pbzx',BLOCK)
        total=0
        while f.tell()<end:
            size,n=struct.unpack('>QQ',take(16))
            assert 0<n<=size<=BLOCK
            b=take(n)
            raw=b if size==n else lzma.decompress(b)
            assert len(raw)==size
            plain.update(raw)
            total+=size
        assert f.tell()==end and packed.hexdigest()==payload.findtext('archived-checksum')
        assert (total,plain.hexdigest())==expected
        assert pkg.stat().st_size < old.stat().st_size

def main():
    arch,folder,target=sys.argv[1:4]
    name='DrumAtlas-1.0.9-macOS-'+arch+'-Setup.pkg'
    old=Path(folder)/name
    dest=Path(target)
    dest.mkdir(parents=True,exist_ok=True)
    pkg=dest/name
    assert not pkg.exists() and sha(old)==SOURCE[arch]
    workers=int(os.environ.get('PACK_WORKERS','3'))
    with tempfile.TemporaryDirectory(prefix='compact-',dir=dest) as tmp:
        temp=Path(tmp)/name
        with old.open('rb') as f, tempfile.TemporaryFile(dir=tmp) as stream:
            tree,base,data=toc(f)
            ordered=sorted(data,key=lambda k:int(data[k].findtext('offset')))
            pieces={k:read_member(f,base,e) for k,e in data.items() if k!='Payload'}
            content=compress(f,base,data['Payload'],stream,workers)
            offset=20
            for k in ordered:
                data[k].find('offset').text=str(offset)
                offset+=int(data[k].findtext('length'))
            xml=b'<?xml version="1.0" encoding="UTF-8"?>\n'+ET.tostring(tree,encoding='utf-8')+b'\n'
            packed=zlib.compress(xml,9)
            with temp.open('xb') as out:
                out.write(HEADER.pack(b'xar!',HEADER.size,1,len(packed),len(xml),1))
                out.write(packed)
                out.write(hashlib.sha1(packed).digest())
                for k in ordered:
                    if k=='Payload':
                        stream.seek(0)
                        shutil.copyfileobj(stream,out,4*1024**2)
                    else:out.write(pieces[k])
        print('Verifying entire unpacked CPIO and all installer metadata',flush=True)
        validate(temp,old,content)
        digest=sha(temp)
        print(json.dumps({'file':name,'size':temp.stat().st_size,'sha256':digest,'original':old.stat().st_size,
                          'cpio_bytes':content[0],'cpio_sha256':content[1],'liblzma':lzma.__name__}),flush=True)
        temp.rename(pkg)
        (dest/(name+'.sha256')).write_bytes((digest+'  '+name+'\n').encode('ascii'))
if __name__=='__main__':main()

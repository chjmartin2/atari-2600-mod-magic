"""Synthetic FAT12 volume for direct-SD playback verification in Stella."""
import struct


def write_test_card(path, bank):
    """A small valid in-memory SD volume for Stella's direct-card model."""
    data=bank.read_bytes()
    clusters=len(data)//512
    image=bytearray(1100*512)
    image[:11]=b'\xeb\x3c\x90MODMAGIC'
    struct.pack_into('<HBHBHHBH',image,11,512,1,1,1,16,1100,0xf8,4)
    image[510:512]=b'\x55\xaa'
    fat=bytearray(2048)
    fat[:3]=b'\xf8\xff\xff'
    for cluster in range(2,clusters+2):
        value=0xfff if cluster==clusters+1 else cluster+1
        start=cluster+cluster//2
        old=int.from_bytes(fat[start:start+2],'little')
        entry=(old&15)|(value<<4) if cluster&1 else (old&0xf000)|value
        fat[start:start+2]=entry.to_bytes(2,'little')
    image[512:2560]=fat
    image[2560:2571]=bank.stem.encode().ljust(8)+b'BIN'
    image[2571]=0x20
    struct.pack_into('<HI',image,2586,2,len(data))
    image[3072:3072+len(data)]=data
    path.write_bytes(image)

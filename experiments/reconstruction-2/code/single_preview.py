"""Visual audit on development footage only."""
import sys
from PIL import Image,ImageDraw
from single_fit import DEV,paths,pcdir,folder,root
from facade_eval import path
def main(groups):
    sheet=Image.new("RGB",(276*len(groups),192*len(DEV)),"white")
    pen=ImageDraw.Draw(sheet)
    for row,n in enumerate(DEV):
        k,b,d,a,gen,held=paths(n,False)
        for col,g in enumerate(groups):
            i=gen[-1] if g.endswith("end") else held[-1]
            g=g.removesuffix("end")
            if g=="src":f=b/"source.png"
            elif g=="A":f=b/"A"/f"{i:02}.png"
            elif g=="PC":f=pcdir(b)/"video"/f"{i:02}.png"
            elif g=="GT":f=path(n,g,i)
            else:f=folder(b)/g/f"{i:02}.png"
            x,y=col*276,row*192
            pen.text((x+4,y+1),f"{n} {g} f{i}",fill="black")
            sheet.paste(Image.open(f).convert("RGB").resize((272,170),Image.Resampling.LANCZOS),(x,y+17))
    sheet.save(root/"results/single15/reports"/sys.argv[1],quality=91)
if __name__=="__main__":main(sys.argv[2:])

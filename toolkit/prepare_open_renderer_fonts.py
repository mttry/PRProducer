"""Prepare audited OFL fonts and static instances; never invoked during rendering."""
import urllib.request,urllib.parse,json,re,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
root=Path(__file__).resolve().parent / 'renderer_fonts'
families=['archivoblack','roboto','righteous','delagothicone','monoton','poppins','opensans','raleway','worksans','bebasneue','comfortaa','dancingscript','stylescript','oswald','cinzel','sendflowers','sansation','barlowcondensed','robotocondensed','lobster','leaguescript']
def run(family):
 try:
  base='https://raw.githubusercontent.com/google/fonts/main/ofl/'+family+'/'
  def fetch(name):return urllib.request.urlopen(base+urllib.parse.quote(name),timeout=30).read()
  meta=fetch('METADATA.pb'); license=fetch('OFL.txt');out=root/family;out.mkdir(exist_ok=True)
  (out/'METADATA.pb').write_bytes(meta);(out/'OFL.txt').write_bytes(license);provenance=[]
  for name in re.findall(r'^  filename: "([^"]+)"',meta.decode(),re.M):
   data=fetch(name);path=out/name;path.write_bytes(data);provenance.append({'file':name,'url':base+urllib.parse.quote(name),'sha256':hashlib.sha256(data).hexdigest()})
   font=TTFont(path)
   if 'fvar' in font:
    for i,instance in enumerate(font['fvar'].instances):
     coords={a.axisTag:a.defaultValue for a in font['fvar'].axes};coords.update(instance.coordinates)
     static=instantiateVariableFont(font,coords,inplace=False,updateFontNames=True)
     ps=static['name'].getDebugName(6)
     dest=out/(ps+'.ttf');static.save(dest);provenance.append({'file':dest.name,'instantiated_from':name,'coordinates':coords,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
  (out/'sources.json').write_text(json.dumps(provenance,indent=2)+'\n');return family,'ok'
 except Exception as e:return family,str(e)
if __name__ == '__main__':
 with ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(run,families):print(result,flush=True)

"""Alpha Model Format (AMF) v1: contentor ZIP com manifesto JSON e checkpoint nativo."""
import hashlib,json,os,tempfile,zipfile
from pathlib import Path
FORMAT="alpha_model_format_v1"
MAX_ARCHIVE=128*1024*1024
MAX_MEMBER=96*1024*1024

def _sha(data): return hashlib.sha256(data).hexdigest()

def export_model(core,name,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(suffix=".json",dir=str(path.parent)); os.close(fd)
    try:
        core.save_model(name,tmp)
        payload=Path(tmp).read_bytes()
        if len(payload)>MAX_MEMBER: raise ValueError("Modelo excede o limite AMF.")
        manifest={"format":FORMAT,"version":1,"name":name,"model_type":core.model_metadata(name).get("model_type"),"checkpoint":{"file":"model.json","sha256":_sha(payload),"size":len(payload)}}
        raw=json.dumps(manifest,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        fd,outtmp=tempfile.mkstemp(prefix=".amf-",suffix=".tmp",dir=str(path.parent)); os.close(fd)
        try:
            with zipfile.ZipFile(outtmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr("manifest.json",raw); z.writestr("model.json",payload)
            os.replace(outtmp,path)
        finally:
            if os.path.exists(outtmp): os.unlink(outtmp)
        return str(path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def inspect(path):
    path=Path(path)
    if path.stat().st_size>MAX_ARCHIVE: raise ValueError("AMF demasiado grande.")
    with zipfile.ZipFile(path,"r") as z:
        names=z.namelist()
        if sorted(names)!=["manifest.json","model.json"]: raise ValueError("Conteudo AMF inesperado.")
        for info in z.infolist():
            if info.file_size>MAX_MEMBER or info.filename.startswith(("/","\\")) or ".." in Path(info.filename).parts: raise ValueError("Entrada AMF invalida.")
        manifest=json.loads(z.read("manifest.json")); model=z.read("model.json")
    if not isinstance(manifest,dict) or manifest.get("format")!=FORMAT or manifest.get("version")!=1: raise ValueError("Versao AMF desconhecida.")
    cp=manifest.get("checkpoint")
    if not isinstance(cp,dict) or cp.get("file")!="model.json" or cp.get("size")!=len(model) or cp.get("sha256")!=_sha(model): raise ValueError("Integridade do checkpoint AMF invalida.")
    return manifest,model

def import_model(core,name,path):
    manifest,payload=inspect(path)
    if name in core.list_models(): raise ValueError("Ja existe um modelo com esse nome.")
    fd,tmp=tempfile.mkstemp(suffix=".json"); os.close(fd)
    try:
        Path(tmp).write_bytes(payload); return core.load_model(name,tmp)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

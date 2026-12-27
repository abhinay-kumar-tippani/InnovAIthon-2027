from pathlib import Path
import zipfile,json,hashlib,sys
z=zipfile.ZipFile(sys.argv[1])
m=json.loads(Path('logs/weight_manifest.json').read_text())
for key in ['base/config.json','base/tokenizer.json','adapter/adapter_config.json']:
    z.getinfo(key)
for name,digest in m['sha256'].items():
    with z.open(name) as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
            raise SystemExit('Hash mismatch: '+name)
    print('Verified',name)
print('Merged parameters:',m['n_params'])

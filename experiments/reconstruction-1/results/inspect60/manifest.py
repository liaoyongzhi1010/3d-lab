from source import Path,sha
files=[p for p in sorted(Path('.').rglob('*')) if p.is_file() and not set(p.parts).intersection({'check','__pycache__','.DS_Store','manifest.sha256'})]
Path('manifest.sha256').write_text(''.join(sha(p)+'  '+str(p)+'\n' for p in files))
print('Files checked:',len(files))

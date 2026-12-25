from manual_stage import files, Board, pathlib
src=pathlib.Path('pc/key0_entry.py.in').read_text().replace('SIZES',repr({k:len(v) for k,v in files.items()}))
compile(src,'boot.py','exec')
pathlib.Path('artifacts/key0_entry.py').write_bytes(src.encode())
with Board('COM3') as board:board.put('boot.py',src.encode(),1023)

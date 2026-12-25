"""Run a program on the attached CanMV board using the CanMV IDE USB protocol."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import time

import serial


class Board:
    def __init__(self, port):
        self.serial = serial.Serial(port, 12000000, timeout=1, write_timeout=8)
        time.sleep(0.4)
        self.serial.reset_input_buffer()
        version = self.query(0x80, 12)
        if len(version) != 12:
            raise RuntimeError('no CanMV IDE version response')
        descriptor = self.query(0x83, 64)
        if b'CanMV K230D ATK-DNK230D' not in descriptor:
            raise RuntimeError(f'unexpected hardware descriptor: {descriptor!r}')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.serial.close()

    def query(self, command, size):
        self.serial.write(struct.pack('<BBI', 0x30, command, size))
        return self.serial.read(size)

    def send(self, command, payload=b''):
        self.serial.write(struct.pack('<BBI', 0x30, command, len(payload)))
        if payload:
            time.sleep(0.01)
            self.serial.write(payload)

    def put(self, name, data, chunk_size=2047):
        encoded = name.encode('ascii')
        if len(encoded) > 63 or name.startswith('/') or '..' in Path(name).parts:
            raise ValueError(f'invalid /sdcard-relative file name: {name}')
        info = struct.pack('<I68s', chunk_size, encoded) + hashlib.sha256(data).digest()
        self.send(0x20, info)
        self.file_status(0xA0, 1024, name)
        for offset in range(0, len(data), chunk_size):
            self.send(0x21, data[offset:offset + chunk_size])
            self.file_status(0xA0, 1024, name)
        previous_timeout = self.serial.timeout
        try:
            self.serial.timeout = 15
            self.file_status(0xA1, 1031, name)
        finally:
            self.serial.timeout = previous_timeout
        print(f'verified {name}: {len(data)} bytes', flush=True)

    def file_status(self, command, expected, name):
        self.serial.write(struct.pack('<BBI', 0x30, command, 4))
        window = b''
        deadline = time.monotonic() + self.serial.timeout
        while time.monotonic() < deadline:
            char = self.serial.read(1)
            if not char:
                break
            window = (window + char)[-4:]
            if len(window) == 4 and window[1:] == b'\x04\x00\x00':
                status = 1024 + window[0]
                if status != expected:
                    raise RuntimeError(f'{name}: board file operation {command:#x} returned {status}')
                return
        raise RuntimeError(f'{name}: board file operation {command:#x} timed out')

    def output(self):
        data = self.query(0x8E, 4)
        if len(data) != 4:
            raise RuntimeError(f'incomplete board stdout length: {data!r}')
        size, = struct.unpack('<I', data)
        if size > 65536:
            raise RuntimeError(f'invalid board stdout length: {size}')
        return self.query(0x8F, size).decode('utf-8', errors='replace') if size else ''

    def run(self, source, timeout=8, stop=True, wait=True):
        if stop:
            self.send(0x06)
            deadline = time.monotonic() + 2
            while self.query(0x87, 4) == b'\x01\x00\x00\x00' and time.monotonic() < deadline:
                time.sleep(0.1)
            if self.query(0x87, 4) == b'\x01\x00\x00\x00':
                raise RuntimeError('the current board script did not stop')
        self.output()
        marker = 'TOMATO_COMMAND_DONE'
        if wait:
            if not source.endswith('\n'):
                source += '\n'
            source += f'print({marker!r})\n'
        payload = source.encode('utf-8')
        self.send(0x05, payload + b'\n' if len(payload) % 64 == 0 else payload)
        text = ''
        expires = time.monotonic() + timeout
        while time.monotonic() < expires:
            time.sleep(0.15)
            part = self.output()
            text += part
            if wait and (marker in text or 'Traceback' in text):
                break
        if wait and marker not in text:
            raise RuntimeError('board command did not finish:\n' + text)
        return text


def code_install(folder):
    files = sorted(path for path in folder.glob('*.py') if path.name != 'main.py')
    if not files:
        raise ValueError(f'no board modules in {folder}')
    lines = ['import os, ubinascii', "try: os.mkdir('/sdcard/tomato')", 'except OSError: pass']
    for file in files:
        encoded = base64.b64encode(file.read_bytes())
        remote = '/sdcard/tomato/' + file.name
        lines.extend([f'with open({remote!r}, "wb") as output:', f'    output.write(ubinascii.a2b_base64({encoded!r}))'])
    lines.append("print(os.listdir('/sdcard/tomato'))")
    return '\n'.join(lines)


def stage_boot(board, folder, only):
    """Stage to /sdcard without overwriting main.py on a running firmware demo."""
    model = folder / 'tomato.kmodel'
    metadata = json.loads((folder / 'model.json').read_text(encoding='utf-8'))
    if hashlib.sha256(model.read_bytes()).hexdigest() != metadata['kmodel_sha256']:
        raise ValueError('kmodel and its metadata do not match')
    files = sorted(path for path in folder.iterdir() if path.is_file())
    launcher = Path(__file__).resolve().parents[1] / 'board' / 'main.py'
    files.append(launcher)
    if only:
        files = [file for file in files if file.name in only]
        if {file.name for file in files} != set(only):
            raise ValueError('a requested staged file is missing')
    for file in files:
        board.put('tomato_stage_' + file.name, file.read_bytes())
    installer = Path(__file__).resolve().parents[1] / 'board' / 'install_on_boot.py'
    config = 'FILES = ' + repr([file.name for file in files]) + '\n'
    board.put('boot.py', config.encode() + installer.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    operators = parser.add_mutually_exclusive_group(required=True)
    operators.add_argument('--run', type=Path)
    operators.add_argument('--install-code', type=Path)
    operators.add_argument('--stage-boot', type=Path,
                           help='install at reboot, for a board inspected to have no existing /sdcard/boot.py')
    operators.add_argument('--inspect', action='store_true')
    operators.add_argument('--stop', action='store_true')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--only', nargs='+', help='stage only named files after a failed installation')
    parser.add_argument('--timeout', type=float, default=8)
    args = parser.parse_args()
    with Board(args.port) as board:
        if args.stage_boot:
            stage_boot(board, args.stage_boot, args.only)
            return
        if args.stop:
            board.send(0x06)
            return
        if args.inspect:
            source = ("import os,sys,nncase_runtime as nn\nprint(os.uname())\n"
                      "print(open('/sdcard/revision.txt').read())\n"
                      "print([item for item in dir(nn) if 'version' in item])\n"
                      "print(os.stat('/sdcard/main.py'))\n")
        elif args.install_code:
            source = code_install(args.install_code)
        else:
            source = args.run.read_text(encoding='utf-8-sig')
        print(board.run(source, timeout=args.timeout, wait=not args.live))


if __name__ == '__main__':
    main()

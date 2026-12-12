import hashlib
import json
import os
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
HASH_BLOCK_BYTES = 1024 * 1024

def read_json(path):
    with open(path) as file:
        return json.load(file)

def write_json(obj, path):
    temporary_path = f'{path}.tmp'
    with open(temporary_path, 'w') as file:
        json.dump(obj, file, indent=1, default=_to_plain_python)
    os.replace(temporary_path, path)

def _to_plain_python(value):
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)

def log(message):
    if not isinstance(message, str):
        message = json.dumps(message, default=_to_plain_python)
    print(message, flush=True)

def content_id(arrays, keys):
    hasher = hashlib.sha256()
    for key in sorted(keys):
        array = np.ascontiguousarray(arrays[key])
        hasher.update(f'{key}|{array.dtype.str}|{array.shape}'.encode())
        hasher.update(array.tobytes())
    return hasher.hexdigest()[:16]

def file_sha256(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as file:
        while True:
            block = file.read(HASH_BLOCK_BYTES)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()

def load_npz(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} is missing; run the stage that produces it first (see README)')
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}

class Config:
    def __init__(self, raw, artifacts=None, data=None):
        self.raw = raw
        self.name = raw['name']
        self.root = Path(artifacts or REPO / 'outputs' / self.name).resolve()
        self.nwb = self._nwb_path(data)

    def _nwb_path(self, data):
        if data:
            return Path(data)
        file_name = self.raw['data'].get('nwb_file')
        if not file_name:
            return None
        data_folder = os.environ.get('BELIEFGEO_DATA') or REPO / 'data'
        return Path(data_folder) / file_name

    def __getitem__(self, key):
        return self.raw[key]

    def path(self, *parts):
        path = self.root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

def load_config(path='config.yaml', artifacts=None, data=None, smoke=False):
    raw = yaml.safe_load(Path(path).read_text())
    smoke_overrides = raw.pop('smoke')
    if smoke:
        for section, override in smoke_overrides.items():
            if isinstance(override, dict) and isinstance(raw.get(section), dict):
                raw[section] = {**raw[section], **override}
            else:
                raw[section] = override
    return Config(raw, artifacts, data)

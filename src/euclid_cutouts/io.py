import h5py
import csv
import os
import numpy as np
from typing import Dict, Any, Optional
import json
import logging

logger = logging.getLogger(__name__)

class HDF5Writer:
    def __init__(self, filename: str, band: str, shape: tuple, config_dict: dict):
        self.filename = filename
        self.band = band
        self.shape = shape
        self._initialize(config_dict)

    def _initialize(self, config_dict: dict):
        if not os.path.exists(os.path.dirname(self.filename)) and os.path.dirname(self.filename) != "":
            os.makedirs(os.path.dirname(self.filename), exist_ok=True)
            
        with h5py.File(self.filename, 'a') as f:
            if 'images' not in f:
                # Create extendable datasets
                f.create_dataset('images', shape=(0, *self.shape), maxshape=(None, *self.shape), dtype='float32')
                f.create_dataset('ra', shape=(0,), maxshape=(None,), dtype='float64')
                f.create_dataset('dec', shape=(0,), maxshape=(None,), dtype='float64')
                
                # Use string objects for IDs to be flexible
                str_dt = h5py.string_dtype(encoding='utf-8')
                f.create_dataset('source_id', shape=(0,), maxshape=(None,), dtype=str_dt)
                f.create_dataset('tile_id', shape=(0,), maxshape=(None,), dtype=str_dt)
                
                # Metadata
                f.attrs['band'] = self.band
                f.attrs['config'] = json.dumps(config_dict)
                f.attrs['pixel_scale'] = 0.1 if self.band.upper() == "VIS" else 0.3

    def append(self, image: np.ndarray, ra: float, dec: float, source_id: int, tile_id: int):
        with h5py.File(self.filename, 'a') as f:
            for ds_name, data in [
                ('images', image[np.newaxis, ...]),
                ('ra', np.array([ra])),
                ('dec', np.array([dec])),
                ('source_id', np.array([str(source_id)], dtype=h5py.string_dtype(encoding='utf-8'))),
                ('tile_id', np.array([str(tile_id)], dtype=h5py.string_dtype(encoding='utf-8')))
            ]:
                ds = f[ds_name]
                ds.resize((ds.shape[0] + 1), axis=0)
                ds[-1] = data

class ManifestLogger:
    def __init__(self, path: str):
        self.path = path
        self._initialized = os.path.exists(path)
        self._processed_ids = set()
        if self._initialized:
            self._load_processed()

    def _load_processed(self):
        with open(self.path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['status'] == 'success':
                    self._processed_ids.add((row['source_id'], row['band']))

    def is_processed(self, source_id: Any, band: str) -> bool:
        return (str(source_id), band) in self._processed_ids

    def log(self, source_id: Any, ra: float, dec: float, band: str, status: str, tile_id: Optional[str] = None, error_msg: str = ""):
        fieldnames = ['source_id', 'ra', 'dec', 'band', 'status', 'tile_id', 'error_msg']
        mode = 'a' if self._initialized else 'w'
        with open(self.path, mode, newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not self._initialized:
                writer.writeheader()
                self._initialized = True
            writer.writerow({
                'source_id': source_id,
                'ra': ra,
                'dec': dec,
                'band': band,
                'status': status,
                'tile_id': tile_id,
                'error_msg': error_msg
            })
        if status == 'success':
            self._processed_ids.add((str(source_id), band))

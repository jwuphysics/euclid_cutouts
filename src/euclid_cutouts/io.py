import h5py
import csv
import os
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
import json
import logging
import threading

logger = logging.getLogger(__name__)


class HDF5Writer:
    """
    Buffered HDF5 writer with batch appends for efficient I/O.
    
    Instead of resizing the dataset for each row (O(N²) total), this class
    buffers data in memory and writes in batches, reducing resize operations
    to O(N/buffer_size).
    
    Uses chunked storage with compression for efficient disk usage and
    append performance.
    """
    
    def __init__(
        self, 
        filename: str, 
        band: str, 
        shape: tuple, 
        config_dict: dict,
        buffer_size: int = 1000,
        compression: str = "gzip",
        compression_opts: int = 4
    ):
        self.filename = filename
        self.band = band
        self.shape = shape  # Shape of a single image (H, W) or (C, H, W)
        self.buffer_size = buffer_size
        self.compression = compression
        self.compression_opts = compression_opts
        
        # Buffer for accumulating data before batch write
        self._buffer: List[Tuple[np.ndarray, float, float, str, str]] = []
        self._lock = threading.Lock()
        self._total_written = 0
        
        self._initialize(config_dict)

    def _initialize(self, config_dict: dict):
        """Initialize HDF5 file with chunked, compressed datasets."""
        if os.path.dirname(self.filename) and not os.path.exists(os.path.dirname(self.filename)):
            os.makedirs(os.path.dirname(self.filename), exist_ok=True)
        
        with h5py.File(self.filename, 'a') as f:
            if 'images' not in f:
                # Chunk size optimized for batch appends
                # First dimension is batch axis, use buffer_size or 100 for chunk
                chunk_batch = min(self.buffer_size, 100)
                img_chunks = (chunk_batch, *self.shape)
                
                # Create extendable datasets with chunking and compression
                f.create_dataset(
                    'images', 
                    shape=(0, *self.shape), 
                    maxshape=(None, *self.shape), 
                    dtype='float32',
                    chunks=img_chunks,
                    compression=self.compression,
                    compression_opts=self.compression_opts,
                    shuffle=True  # Improves compression ratio
                )
                
                # Scalar datasets - chunk by buffer_size
                scalar_chunks = (min(self.buffer_size, 1000),)
                f.create_dataset(
                    'ra', 
                    shape=(0,), 
                    maxshape=(None,), 
                    dtype='float64',
                    chunks=scalar_chunks
                )
                f.create_dataset(
                    'dec', 
                    shape=(0,), 
                    maxshape=(None,), 
                    dtype='float64',
                    chunks=scalar_chunks
                )
                
                # String datasets
                str_dt = h5py.string_dtype(encoding='utf-8')
                f.create_dataset(
                    'source_id', 
                    shape=(0,), 
                    maxshape=(None,), 
                    dtype=str_dt,
                    chunks=scalar_chunks
                )
                f.create_dataset(
                    'tile_id', 
                    shape=(0,), 
                    maxshape=(None,), 
                    dtype=str_dt,
                    chunks=scalar_chunks
                )
                
                # Metadata
                f.attrs['band'] = self.band
                f.attrs['config'] = json.dumps(config_dict)
                f.attrs['pixel_scale'] = 0.1 if self.band.upper() == "VIS" else 0.3

    def append(self, image: np.ndarray, ra: float, dec: float, source_id: Any, tile_id: Any):
        """
        Add a cutout to the buffer. Automatically flushes when buffer is full.
        
        Thread-safe for use with concurrent processing.
        """
        with self._lock:
            self._buffer.append((
                image.astype(np.float32),
                float(ra),
                float(dec),
                str(source_id),
                str(tile_id)
            ))
            
            if len(self._buffer) >= self.buffer_size:
                self._flush_unlocked()
    
    def _flush_unlocked(self):
        """Internal flush without lock (caller must hold lock)."""
        if not self._buffer:
            return
        
        n = len(self._buffer)
        
        # Prepare batched arrays
        images = np.stack([item[0] for item in self._buffer], axis=0)
        ras = np.array([item[1] for item in self._buffer], dtype=np.float64)
        decs = np.array([item[2] for item in self._buffer], dtype=np.float64)
        source_ids = np.array([item[3] for item in self._buffer], dtype=h5py.string_dtype(encoding='utf-8'))
        tile_ids = np.array([item[4] for item in self._buffer], dtype=h5py.string_dtype(encoding='utf-8'))
        
        with h5py.File(self.filename, 'a') as f:
            old_size = f['images'].shape[0]
            new_size = old_size + n
            
            # Single resize for all datasets
            f['images'].resize(new_size, axis=0)
            f['ra'].resize(new_size, axis=0)
            f['dec'].resize(new_size, axis=0)
            f['source_id'].resize(new_size, axis=0)
            f['tile_id'].resize(new_size, axis=0)
            
            # Batch write all data
            f['images'][old_size:new_size] = images
            f['ra'][old_size:new_size] = ras
            f['dec'][old_size:new_size] = decs
            f['source_id'][old_size:new_size] = source_ids
            f['tile_id'][old_size:new_size] = tile_ids
        
        self._total_written += n
        self._buffer.clear()
        logger.debug(f"Flushed {n} cutouts to {self.filename} (total: {self._total_written})")
    
    def flush(self):
        """Manually flush the buffer to disk."""
        with self._lock:
            self._flush_unlocked()
    
    def close(self):
        """Flush any remaining data and close the writer."""
        self.flush()
        logger.info(f"HDF5Writer closed: {self._total_written} cutouts written to {self.filename}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
    
    @property
    def count(self) -> int:
        """Total number of cutouts written (including buffered)."""
        with self._lock:
            return self._total_written + len(self._buffer)


class ManifestLogger:
    """
    Thread-safe manifest logger for tracking cutout extraction status.
    
    Buffers log entries and writes in batches for better I/O performance.
    """
    
    def __init__(self, path: str, buffer_size: int = 100):
        self.path = path
        self.buffer_size = buffer_size
        self._initialized = os.path.exists(path)
        self._processed_ids: set = set()
        self._buffer: List[dict] = []
        self._lock = threading.Lock()
        
        if self._initialized:
            self._load_processed()

    def _load_processed(self):
        """Load previously processed source/band pairs for resume support."""
        try:
            with open(self.path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get('status') == 'success':
                        self._processed_ids.add((row['source_id'], row['band']))
        except Exception as e:
            logger.warning(f"Could not load manifest {self.path}: {e}")

    def is_processed(self, source_id: Any, band: str) -> bool:
        """Check if a source/band combination has already been successfully processed."""
        return (str(source_id), band) in self._processed_ids

    def log(
        self, 
        source_id: Any, 
        ra: float, 
        dec: float, 
        band: str, 
        status: str, 
        tile_id: Optional[str] = None,
        size_pix: Optional[int] = None,
        error_msg: str = ""
    ):
        """
        Log a cutout extraction result. Buffers entries and writes in batches.
        
        Thread-safe for use with concurrent processing.
        """
        entry = {
            'source_id': str(source_id),
            'ra': ra,
            'dec': dec,
            'band': band,
            'status': status,
            'tile_id': tile_id or '',
            'size_pix': size_pix if size_pix is not None else '',
            'error_msg': error_msg
        }
        
        with self._lock:
            self._buffer.append(entry)
            
            if status == 'success':
                self._processed_ids.add((str(source_id), band))
            
            if len(self._buffer) >= self.buffer_size:
                self._flush_unlocked()
    
    def _flush_unlocked(self):
        """Internal flush without lock."""
        if not self._buffer:
            return
        
        fieldnames = ['source_id', 'ra', 'dec', 'band', 'status', 'tile_id', 'size_pix', 'error_msg']
        mode = 'a' if self._initialized else 'w'
        
        with open(self.path, mode, newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not self._initialized:
                writer.writeheader()
                self._initialized = True
            writer.writerows(self._buffer)
        
        self._buffer.clear()
    
    def flush(self):
        """Manually flush the buffer to disk."""
        with self._lock:
            self._flush_unlocked()
    
    def close(self):
        """Flush any remaining entries and close the logger."""
        self.flush()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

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


def reorder_hdf5(
    hdf5_path: str,
    source_ids_ordered: List[str],
    output_path: Optional[str] = None,
    chunk_size: int = 10000
) -> str:
    """
    Reorder HDF5 datasets to match a specified source ID ordering.
    
    After tile-based processing, cutouts appear in the HDF5 file grouped by
    tile rather than in catalog order. This function rewrites the datasets
    so rows appear in the same order as the input catalog.
    
    Parameters
    ----------
    hdf5_path : str
        Path to the HDF5 file to reorder
    source_ids_ordered : List[str]
        Source IDs in the desired output order
    output_path : str, optional
        Path for the reordered file. If None, overwrites the input file
        by writing to a temp file and renaming.
    chunk_size : int
        Number of rows to process at a time (controls memory usage)
        
    Returns
    -------
    str
        Path to the reordered HDF5 file
    """
    import tempfile
    import shutil
    
    if output_path is None:
        # Write to temp file, then replace original
        fd, tmp_path = tempfile.mkstemp(suffix='.h5', dir=os.path.dirname(hdf5_path))
        os.close(fd)
        output_path = tmp_path
        replace_original = True
    else:
        replace_original = False
    
    with h5py.File(hdf5_path, 'r') as src:
        # Build mapping from source_id -> current row index
        existing_ids = src['source_id'][:].astype(str)
        id_to_idx = {sid: i for i, sid in enumerate(existing_ids)}
        
        # Compute permutation: new position -> old position
        # Only include IDs that exist in the file
        perm = []
        missing = []
        for sid in source_ids_ordered:
            if sid in id_to_idx:
                perm.append(id_to_idx[sid])
            else:
                missing.append(sid)
        
        if missing:
            logger.warning(f"Reorder: {len(missing)} source IDs not found in HDF5, skipping them")
        
        if len(perm) == 0:
            raise ValueError("No matching source IDs found in HDF5 file")
        
        perm = np.array(perm, dtype=np.int64)
        n_out = len(perm)
        
        with h5py.File(output_path, 'w') as dst:
            # Copy attributes
            for key, val in src.attrs.items():
                dst.attrs[key] = val
            
            # Get dataset names and shapes
            datasets = ['images', 'ra', 'dec', 'source_id', 'tile_id']
            
            # Create output datasets with correct shapes
            for name in datasets:
                if name not in src:
                    continue
                    
                src_ds = src[name]
                shape = (n_out,) + src_ds.shape[1:]
                
                # Preserve compression settings for images
                if name == 'images':
                    dst.create_dataset(
                        name,
                        shape=shape,
                        dtype=src_ds.dtype,
                        chunks=src_ds.chunks,
                        compression=src_ds.compression,
                        compression_opts=src_ds.compression_opts,
                        shuffle=True
                    )
                else:
                    chunks = src_ds.chunks if src_ds.chunks else None
                    dst.create_dataset(name, shape=shape, dtype=src_ds.dtype, chunks=chunks)
            
            # Copy data in chunks, reordered
            for start in range(0, n_out, chunk_size):
                end = min(start + chunk_size, n_out)
                chunk_perm = perm[start:end]
                
                # Sort indices for efficient read (HDF5 requires sorted indices)
                sort_order = np.argsort(chunk_perm)
                sorted_indices = chunk_perm[sort_order]
                unsort_order = np.argsort(sort_order)
                
                for name in datasets:
                    if name not in src:
                        continue
                    # Read in sorted order, then unsort to match desired output order
                    data = src[name][sorted_indices.tolist()]
                    dst[name][start:end] = data[unsort_order]
                
                logger.debug(f"Reordered rows {start}-{end} of {n_out}")
    
    if replace_original:
        shutil.move(output_path, hdf5_path)
        logger.info(f"Reordered {hdf5_path} in place ({n_out} rows)")
        return hdf5_path
    else:
        logger.info(f"Wrote reordered HDF5 to {output_path} ({n_out} rows)")
        return output_path


def reorder_hdf5_from_catalog(
    hdf5_path: str,
    catalog_path: str,
    id_column: str = "id",
    output_path: Optional[str] = None
) -> str:
    """
    Reorder HDF5 datasets to match the row order of an input catalog.
    
    Convenience wrapper around reorder_hdf5 that reads source IDs from
    a FITS or CSV catalog file.
    
    Parameters
    ----------
    hdf5_path : str
        Path to the HDF5 file to reorder
    catalog_path : str
        Path to the input catalog (FITS or CSV)
    id_column : str
        Column name containing source IDs (default: "id")
    output_path : str, optional
        Path for the reordered file. If None, overwrites in place.
        
    Returns
    -------
    str
        Path to the reordered HDF5 file
    """
    from .catalog import load_catalog
    
    catalog = load_catalog(catalog_path)
    
    # Extract IDs in catalog order
    if id_column in catalog.colnames:
        source_ids = [str(row[id_column]) for row in catalog]
    else:
        # Fall back to row index if no ID column
        source_ids = [str(i) for i in range(len(catalog))]
        logger.warning(f"No '{id_column}' column found, using row indices as IDs")
    
    return reorder_hdf5(hdf5_path, source_ids, output_path=output_path)

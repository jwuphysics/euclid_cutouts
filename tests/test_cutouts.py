import pytest
import os
import numpy as np
from astropy.table import Table
from astropy import units as u
from euclid_cutouts.config import CutoutConfig
from euclid_cutouts.catalog import load_catalog
from euclid_cutouts.io import HDF5Writer, ManifestLogger

def test_config_units():
    config = CutoutConfig(bands=["VIS"], size=1, size_unit="arcmin")
    assert config.get_angular_size("VIS") == 1 * u.arcmin
    # VIS scale is 0.1"/pix, so 1 arcmin = 60" = 600 pixels
    assert config.get_pixel_size("VIS") == 600
    
    config_pix = CutoutConfig(bands=["VIS"], size=128, size_unit="pixels")
    assert config_pix.get_pixel_size("VIS") == 128
    # 128 pixels * 0.1"/pix = 12.8"
    assert config_pix.get_angular_size("VIS") == 12.8 * u.arcsec

def test_catalog_loading(tmp_path):
    catalog_path = tmp_path / "test.csv"
    with open(catalog_path, "w") as f:
        f.write("RA,Dec,ID\n273.8667,64.525,gal1\n")
    
    table = load_catalog(str(catalog_path))
    assert len(table) == 1
    assert "ra" in table.colnames
    assert "dec" in table.colnames
    assert table['id'][0] == "gal1"

def test_hdf5_writer(tmp_path):
    h5_path = tmp_path / "test.h5"
    config = {"bands": ["VIS"], "size": 64}
    writer = HDF5Writer(str(h5_path), "VIS", (64, 64), config)
    
    img = np.random.rand(64, 64).astype(np.float32)
    writer.append(img, 1.0, 2.0, 123, 456)
    
    import h5py
    with h5py.File(h5_path, 'r') as f:
        assert f['images'].shape == (1, 64, 64)
        assert f.attrs['band'] == "VIS"
        assert f['ra'][0] == 1.0

def test_manifest_logger(tmp_path):
    manifest_path = tmp_path / "manifest.csv"
    logger = ManifestLogger(str(manifest_path))
    
    logger.log("source1", 1.0, 2.0, "VIS", "success", tile_id="tileA")
    assert logger.is_processed("source1", "VIS")
    assert not logger.is_processed("source2", "VIS")
    
    # Reload should work
    logger2 = ManifestLogger(str(manifest_path))
    assert logger2.is_processed("source1", "VIS")

@pytest.mark.integration
def test_integration_single_source(tmp_path):
    """Real network test for a single source in Euclid Deep Field North."""
    from euclid_cutouts.cli import process_source
    from euclid_cutouts.config import CutoutConfig
    from euclid_cutouts.query import ImageQueryManager
    from euclid_cutouts.io import HDF5Writer, ManifestLogger
    from dataclasses import asdict
    import h5py

    config = CutoutConfig(
        bands=["VIS"],
        size=64,
        size_unit="pixels",
        output_dir=str(tmp_path),
        manifest_path=str(tmp_path / "manifest.csv"),
        resume=False
    )
    
    query_manager = ImageQueryManager()
    manifest = ManifestLogger(config.manifest_path)
    h5_path = tmp_path / "cutouts_VIS.h5"
    writers = {"VIS": HDF5Writer(str(h5_path), "VIS", (64, 64), asdict(config))}
    
    # Coordinate from IRSA tutorial
    source = {"ra": 273.8667, "dec": 64.525, "id": "test_gal"}
    
    res = process_source(source, "VIS", config, query_manager, writers, manifest)
    
    assert res[2] == "success"
    assert os.path.exists(h5_path)
    
    with h5py.File(h5_path, 'r') as f:
        assert f['images'].shape == (1, 64, 64)
        assert not np.all(f['images'][0] == 0)


import pytest
import os
import numpy as np
from astropy.table import Table
from astropy import units as u
from euclid_cutouts.config import CutoutConfig
from euclid_cutouts.catalog import load_catalog
from euclid_cutouts.io import HDF5Writer, ManifestLogger


def test_config_units():
    """Test pixel/angular size conversions."""
    config = CutoutConfig(bands=["VIS"], size=1, size_unit="arcmin")
    assert config.get_angular_size("VIS") == 1 * u.arcmin
    # VIS scale is 0.1"/pix, so 1 arcmin = 60" = 600 pixels
    assert config.get_pixel_size("VIS") == 600
    
    config_pix = CutoutConfig(bands=["VIS"], size=128, size_unit="pixels")
    assert config_pix.get_pixel_size("VIS") == 128
    # 128 pixels * 0.1"/pix = 12.8"
    assert config_pix.get_angular_size("VIS") == 12.8 * u.arcsec


def test_config_nisp_scale():
    """Test NISP pixel scale calculations."""
    config = CutoutConfig(bands=["NISP"], size=1, size_unit="arcmin")
    # NISP scale is 0.3"/pix, so 1 arcmin = 60" = 200 pixels
    assert config.get_pixel_size("NISP_Y") == 200
    assert config.get_pixel_size("NISP_J") == 200


def test_config_validation():
    """Test configuration validation."""
    config = CutoutConfig(bands=["VIS"], size=128)
    config.validate()  # Should not raise
    
    with pytest.raises(ValueError, match="Unknown band"):
        bad_config = CutoutConfig(bands=["INVALID"], size=128)
        bad_config.validate()


def test_catalog_loading(tmp_path):
    """Test catalog loading from CSV."""
    catalog_path = tmp_path / "test.csv"
    with open(catalog_path, "w") as f:
        f.write("RA,Dec,ID\n273.8667,64.525,gal1\n")
    
    table = load_catalog(str(catalog_path))
    assert len(table) == 1
    assert "ra" in table.colnames
    assert "dec" in table.colnames
    assert table['id'][0] == "gal1"


def test_hdf5_writer_batch(tmp_path):
    """Test buffered HDF5 writes."""
    h5_path = tmp_path / "test.h5"
    config = {"bands": ["VIS"], "size": 64}
    
    with HDF5Writer(str(h5_path), "VIS", (64, 64), config, buffer_size=5) as writer:
        # Write 7 items (should trigger one flush at 5, leave 2 in buffer)
        for i in range(7):
            img = np.random.rand(64, 64).astype(np.float32)
            writer.append(img, 1.0 + i * 0.1, 2.0 + i * 0.1, f"src_{i}", f"tile_{i}")
        
        # Count should include buffered items
        assert writer.count == 7
    
    # After close, all should be written
    import h5py
    with h5py.File(h5_path, 'r') as f:
        assert f['images'].shape == (7, 64, 64)
        assert f.attrs['band'] == "VIS"
        assert f['ra'].shape == (7,)


def test_hdf5_compression(tmp_path):
    """Test that HDF5 uses chunked storage with compression."""
    h5_path = tmp_path / "test_compressed.h5"
    config = {"bands": ["VIS"], "size": 64}
    
    with HDF5Writer(str(h5_path), "VIS", (64, 64), config, buffer_size=10) as writer:
        for i in range(10):
            img = np.random.rand(64, 64).astype(np.float32)
            writer.append(img, 1.0, 2.0, f"src_{i}", f"tile_{i}")
    
    import h5py
    with h5py.File(h5_path, 'r') as f:
        ds = f['images']
        # Check chunking and compression
        assert ds.chunks is not None
        assert ds.compression == 'gzip'


def test_manifest_logger_batch(tmp_path):
    """Test buffered manifest logging."""
    manifest_path = tmp_path / "manifest.csv"
    
    with ManifestLogger(str(manifest_path), buffer_size=3) as logger:
        # Write 5 entries (should flush at 3, leave 2 in buffer)
        for i in range(5):
            logger.log(f"source{i}", 1.0, 2.0, "VIS", "success", tile_id="tileA")
        
        # Check that first 3 are already processed
        assert logger.is_processed("source0", "VIS")
        assert logger.is_processed("source4", "VIS")  # In-memory tracking
    
    # After close, all should be on disk
    logger2 = ManifestLogger(str(manifest_path))
    for i in range(5):
        assert logger2.is_processed(f"source{i}", "VIS")


def test_manifest_resume(tmp_path):
    """Test manifest-based resume functionality."""
    manifest_path = tmp_path / "manifest.csv"
    
    # First run
    logger1 = ManifestLogger(str(manifest_path), buffer_size=10)
    logger1.log("source1", 1.0, 2.0, "VIS", "success", tile_id="tileA")
    logger1.log("source2", 1.0, 2.0, "VIS", "failed_extraction", tile_id="tileA")
    logger1.close()
    
    # Resume run
    logger2 = ManifestLogger(str(manifest_path))
    assert logger2.is_processed("source1", "VIS")  # Success -> skip
    assert not logger2.is_processed("source2", "VIS")  # Failure -> retry
    assert not logger2.is_processed("source3", "VIS")  # New -> process


@pytest.mark.integration
def test_integration_single_source(tmp_path):
    """Real network test for a single source in Euclid Deep Field North."""
    from euclid_cutouts.cli import process_source
    from euclid_cutouts.config import CutoutConfig
    from euclid_cutouts.query import ImageQueryManager
    from euclid_cutouts.io import HDF5Writer, ManifestLogger
    from dataclasses import asdict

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
    
    # Flush writers
    writers["VIS"].close()
    manifest.close()
    
    assert res[2] == "success"
    assert os.path.exists(h5_path)
    
    import h5py
    with h5py.File(h5_path, 'r') as f:
        assert f['images'].shape == (1, 64, 64)
        assert not np.all(f['images'][0] == 0)

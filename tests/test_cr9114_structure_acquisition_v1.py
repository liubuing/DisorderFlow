"""Structure acquisition integrity tests; no evaluation or model fitting."""
import io
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import audit_cr9114_geometry_sensitivity_v1 as audit


def test_existing_pinned_structure_uses_no_network():
    if not audit.FQY_DST.exists():
        pytest.skip('Pinned local 4FQY fixture unavailable')
    with patch.object(audit.urllib.request, 'urlopen', side_effect=AssertionError('network')):
        assert audit.ensure_fqy_structure() == audit.FQY_DST


def test_teo2023_data_local_copy(tmp_path):
    if not audit.FQY_DST.exists():
        pytest.skip('Pinned local 4FQY fixture unavailable')
    destination = tmp_path / 'data/4FQY.pdb'
    with patch.object(audit.urllib.request, 'urlopen', side_effect=AssertionError('network')):
        result = audit.ensure_fqy_structure(destination, [audit.FQY_DST])
    assert audit.digest(result) == audit.FQY_SHA256


def test_rcsb_fallback_verifies_before_writing(tmp_path):
    if not audit.FQY_DST.exists():
        pytest.skip('Pinned local 4FQY fixture unavailable')
    data = audit.FQY_DST.read_bytes()
    destination = tmp_path / 'data/4FQY.pdb'
    with patch.object(audit.urllib.request, 'urlopen', return_value=io.BytesIO(data)) as fetch:
        assert audit.ensure_fqy_structure(destination, []) == destination
    assert fetch.call_args.args[0].full_url == audit.FQY_URL
    assert audit.digest(destination) == audit.FQY_SHA256
    assert list(destination.parent.glob('*.tmp')) == []


def test_invalid_download_leaves_no_destination(tmp_path):
    destination = tmp_path / '4FQY.pdb'
    with patch.object(audit.urllib.request, 'urlopen', return_value=io.BytesIO(b'error page')):
        with pytest.raises(ValueError, match='source checksum mismatch'):
            audit.ensure_fqy_structure(destination, [])
    assert not destination.exists()


def test_bad_existing_copy_is_not_replaced(tmp_path):
    destination = tmp_path / '4FQY.pdb'
    destination.write_bytes(b'local file')
    with patch.object(audit.urllib.request, 'urlopen', side_effect=AssertionError('network')):
        with pytest.raises(ValueError, match='Pinned 4FQY checksum mismatch'):
            audit.ensure_fqy_structure(destination, [audit.FQY_DST])
    assert destination.read_bytes() == b'local file'


def test_network_failure_leaves_no_destination(tmp_path):
    destination = Path(tmp_path) / '4FQY.pdb'
    with patch.object(audit.urllib.request, 'urlopen', side_effect=OSError('offline')):
        with pytest.raises(OSError, match='offline'):
            audit.ensure_fqy_structure(destination, [])
    assert not destination.exists()

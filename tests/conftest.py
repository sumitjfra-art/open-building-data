import shutil
import tempfile
import uuid
from pathlib import Path

import pytest


@pytest.fixture
def tmp_path():
    p = Path(tempfile.gettempdir()) / f"pytest-{uuid.uuid4().hex}"
    p.mkdir(mode=0o777)
    yield p
    shutil.rmtree(p, ignore_errors=True)

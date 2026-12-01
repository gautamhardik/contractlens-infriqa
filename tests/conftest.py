"""Shared test configuration.

- Uploads go to a temporary directory, so tests never leave PDFs in Data/uploads
  (which previously hid the 18-contract corpus from the server).
- The LLM is forced offline so tests are deterministic and never call the network.
- No API keys are configured; anonymous requests get the admin role so upload and
  delete endpoints can be exercised. Auth itself is tested in test_auth.py.
"""
import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="contractlens_test_")
os.environ["CONTRACTLENS_UPLOADS_DIR"] = os.path.join(_TMP, "uploads")
os.environ.setdefault("CONTRACTLENS_CACHE_DIR", os.path.join("Data", "cache"))
os.environ["LLM_PROVIDER"] = "none"
os.environ["NVIDIA_API_KEY"] = ""
os.environ["CONTRACTLENS_DENSE"] = "lsa"
os.environ["CONTRACTLENS_ANON_ROLE"] = "admin"
os.environ.pop("CONTRACTLENS_API_KEYS", None)
os.environ.pop("CONTRACTLENS_API_KEY", None)
os.environ["CONTRACTLENS_LOG_FORMAT"] = "text"

"""Windows workarounds. Import this before using voyageai / supabase.

1. platform.uname() crash (Python 3.12+ on Windows)
   voyageai calls platform.uname() to build its User-Agent header. Python asks
   WMI for CPU info; when the WMI service is slow the query times out
   (WinError 258) and a retry returns partial data -> KeyError: 'Architecture'.
   Making the WMI query raise OSError sends Python down its normal fallback
   path (PROCESSOR_* environment variables).

2. CERTIFICATE_VERIFY_FAILED behind antivirus HTTPS scanning
   Antivirus products (e.g. AVG Web Shield) re-sign HTTPS traffic with their
   own root CA. Windows trusts that root, but Python's bundled certifi CAs do
   not. truststore makes Python verify against the OS certificate store.
"""
import platform
import sys

if sys.platform == "win32" and hasattr(platform, "_wmi_query"):
    def _no_wmi(*args, **kwargs):
        raise OSError("WMI query disabled (see windows_compat.py)")

    platform._wmi_query = _no_wmi

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

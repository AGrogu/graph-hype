import ssl
from pathlib import Path


def tls_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    system_bundle = Path("/etc/ssl/cert.pem")
    if not context.get_ca_certs() and system_bundle.is_file():
        context.load_verify_locations(cafile=system_bundle)
    return context

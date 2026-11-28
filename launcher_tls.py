"""Issue local HTTPS certificates for the launcher using a per-user CA."""
from datetime import datetime, timedelta, timezone
from ipaddress import ip_address
from pathlib import Path
import shutil
import socket
import tempfile

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


def _builder(subject, issuer, key, now, expires):
    return (x509.CertificateBuilder()
            .subject_name(subject).issuer_name(issuer).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5)).not_valid_after(expires))


def _write_key(path, key):
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                       serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))


def _authority(root, now):
    folder = root / "authority"
    if not folder.exists():
        staging = Path(tempfile.mkdtemp(dir=root))
        try:
            key = ec.generate_private_key(ec.SECP256R1())
            name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "SpeechSummarizer Local CA")])
            cert = (_builder(name, name, key, now, now + timedelta(days=3650))
                    .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
                    .add_extension(x509.KeyUsage(False, False, False, False, False, True, True,
                                                 False, False), critical=True)
                    .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
                    .sign(key, hashes.SHA256()))
            _write_key(staging / "ca-key.pem", key)
            (staging / "ca.cer").write_bytes(cert.public_bytes(serialization.Encoding.DER))
            try:
                staging.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    cert = x509.load_der_x509_certificate((folder / "ca.cer").read_bytes())
    key = serialization.load_pem_private_key((folder / "ca-key.pem").read_bytes(), password=None)
    if cert.public_key() != key.public_key() or not cert.not_valid_before_utc <= now < cert.not_valid_after_utc:
        raise ValueError("保存済みの認証局の証明書と秘密鍵、または有効期限を確認してください。")
    return cert, key


def issue_certificate(root: Path, host: str, local_addresses=()):
    addresses = {"127.0.0.1", "::1"}
    if host != "localhost":
        selected = ip_address(host)
        if selected.is_unspecified:
            addresses.update(addr for addr in local_addresses if addr != "localhost")
        else:
            addresses.add(host)
    ips = {ip_address(addr.split("%")[0]) for addr in addresses}
    names = [x509.DNSName("localhost")]
    hostname = socket.gethostname()
    if hostname and hostname.lower() != "localhost":
        names.append(x509.DNSName(hostname.encode("idna").decode("ascii")))
    names.extend(x509.IPAddress(ip) for ip in ips if not ip.is_unspecified)

    now = datetime.now(timezone.utc)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    ca, ca_key = _authority(root, now)
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "SpeechSummarizer")])
    cert = (_builder(subject, ca.subject, key, now, min(now + timedelta(days=365), ca.not_valid_after_utc))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(True, False, False, False, False, False, False,
                                         False, False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .add_extension(x509.SubjectAlternativeName(names), critical=False)
            .sign(ca_key, hashes.SHA256()))
    folder = Path(tempfile.mkdtemp(prefix="server-", dir=root))
    try:
        _write_key(folder / "key.pem", key)
        (folder / "cert.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        # Keep the distributable certificate separate from both private keys.
        public = root / "public"
        public.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=public, delete=False) as out:
            out.write(ca.public_bytes(serialization.Encoding.DER))
        Path(out.name).replace(public / "SpeechSummarizer-CA.cer")
    except Exception:
        shutil.rmtree(folder)
        raise
    return folder / "cert.pem", folder / "key.pem", public / "SpeechSummarizer-CA.cer"

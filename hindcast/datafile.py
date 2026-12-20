#!/usr/bin/env python3
"""Profil-Datendatei ver- und entschlüsseln (für das Artefakt im öffentlichen Repo).

Schlüssel: Umgebungsvariable PROFILE_DATA_KEY (Repo-Secret gleichen Namens) oder Abfrage.

  python hindcast/datafile.py encrypt schneeprofile.tar.gz schneeprofile.tar.gz.enc
  python hindcast/datafile.py decrypt schneeprofile.tar.gz.enc schneeprofile.tar.gz
  tar -xzf schneeprofile.tar.gz

Braucht: pip install cryptography
"""
import base64
import getpass
import os
import sys

MAGIC = b"SNPF1"


def _key(password: str, salt: bytes) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=390_000)
    return base64.urlsafe_b64encode(kdf.derive(password.encode()))


def encrypt_bytes(data: bytes, pw: str) -> bytes:
    from cryptography.fernet import Fernet
    salt = os.urandom(16)
    return MAGIC + salt + Fernet(_key(pw, salt)).encrypt(data)


def decrypt_bytes(data: bytes, pw: str) -> bytes:
    """Entschlüsseln; ValueError bei falschem Format oder Schlüssel."""
    from cryptography.fernet import Fernet, InvalidToken
    if not data.startswith(MAGIC):
        raise ValueError("keine verschlüsselte Datei")
    salt = data[len(MAGIC):len(MAGIC) + 16]
    try:
        return Fernet(_key(pw, salt)).decrypt(data[len(MAGIC) + 16:])
    except InvalidToken:
        raise ValueError("falscher Schlüssel") from None


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("encrypt", "decrypt"):
        sys.exit(__doc__)
    from cryptography.fernet import Fernet, InvalidToken
    mode, src, dst = sys.argv[1:]
    pw = os.environ.get("PROFILE_DATA_KEY") or getpass.getpass("Schlüssel (PROFILE_DATA_KEY): ")
    data = open(src, "rb").read()
    if mode == "encrypt":
        salt = os.urandom(16)
        out = MAGIC + salt + Fernet(_key(pw, salt)).encrypt(data)
    else:
        if not data.startswith(MAGIC):
            sys.exit("keine verschlüsselte Profildatei")
        salt = data[len(MAGIC):len(MAGIC) + 16]
        try:
            out = Fernet(_key(pw, salt)).decrypt(data[len(MAGIC) + 16:])
        except InvalidToken:
            sys.exit("falscher Schlüssel")
    open(dst, "wb").write(out)
    print(f"{mode}: {src} -> {dst} ({len(out)} Bytes)")


if __name__ == "__main__":
    main()

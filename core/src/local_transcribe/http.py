"""HTTP to the engines the app starts on 127.0.0.1."""
import io
import uuid
from pathlib import Path

import requests

BLOCK = 1 << 20


def local_session() -> requests.Session:
    # On Windows, requests reads the system proxy from the registry and sends 127.0.0.1 through it unless the user
    # listed it as an exception; local engines must never go through a proxy. Model downloads keep the user's proxy.
    session = requests.Session()
    session.trust_env = False
    return session


LOCAL = local_session()


class Multipart:
    """A multipart/form-data body for requests' data=, sent with its Content-Length as it is iterated: the fields, then
    the file in blocks, then the closing boundary. requests' files= builds the whole body in memory first (684 MiB
    for the WAV of a 3 h video)."""

    def __init__(self, fields: dict[str, str], name: str, filename: str, content: Path | bytes,
                 mime: str = "application/octet-stream"):
        self.boundary = uuid.uuid4().hex
        self.content_type = f"multipart/form-data; boundary={self.boundary}"
        filename = filename.translate({10: "%0A", 13: "%0D", 34: "%22"})  # as urllib3 escapes it
        self.head = b"".join(f'--{self.boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                             for k, v in fields.items())
        self.head += (f'--{self.boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                      f"Content-Type: {mime}\r\n\r\n").encode()
        self.tail = f"\r\n--{self.boundary}--\r\n".encode()
        self.content = content
        self.size = content.stat().st_size if isinstance(content, Path) else len(content)

    def __len__(self) -> int:
        return len(self.head) + self.size + len(self.tail)

    def __iter__(self):
        yield self.head
        with open(self.content, "rb") if isinstance(self.content, Path) else io.BytesIO(self.content) as f:
            while block := f.read(BLOCK):
                yield block
        yield self.tail

"""HTTP access to the Pi camera through a password-authenticated SSH channel."""

from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException, HTTPResponse
from pathlib import Path
from urllib.parse import urlsplit


def connect_password(host, username, password):
    try:
        import paramiko
    except ImportError:
        raise OSError("Password login requires Paramiko in the laptop's Python environment.") from None

    client = paramiko.SSHClient()
    try:
        client.load_system_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        client.connect(
            host, username=username, password=password, allow_agent=False, look_for_keys=False,
            timeout=5, banner_timeout=5, auth_timeout=5,
        )
    except FileNotFoundError:
        client.close()
        raise OSError("Verify the Pi's host key once in OpenSSH before using password login.") from None
    except paramiko.AuthenticationException:
        client.close()
        raise OSError("The Pi rejected the SSH username or password.") from None
    except paramiko.SSHException:
        client.close()
        raise OSError("SSH negotiation failed. Check that the Pi's host key is trusted and matches.") from None
    except (OSError, ValueError):
        client.close()
        raise
    return client


@contextmanager
def open_camera_request(client, url, method, timeout):
    """Open a short-lived channel to the camera server on the Pi's loopback."""
    from paramiko import SSHException

    transport = client.get_transport()
    if transport is None or not transport.is_active():
        raise OSError("SSH disconnected. Reconnect to the Pi.")

    target = urlsplit(url)
    path = target.path + ("?" + target.query if target.query else "")
    connection = HTTPConnection("127.0.0.1", 8080, timeout=timeout)
    try:
        channel = transport.open_channel(
            "direct-tcpip", ("127.0.0.1", 8080), ("127.0.0.1", 0), timeout=timeout,
        )
        connection.sock = channel
        channel.settimeout(timeout)
        connection.request(method, path)
        # HTTPConnection.getresponse() closes its socket early for HTTP/1.0.
        # Keep the SSH channel open until the caller finishes reading the body.
        with HTTPResponse(channel, method=method) as response:
            response.begin()
            if response.status >= 400:
                raise OSError(f"Camera server returned HTTP {response.status}: {response.reason}")
            yield response
    except (HTTPException, SSHException) as error:
        raise OSError("The Pi camera service is unavailable through SSH.") from error
    finally:
        connection.close()

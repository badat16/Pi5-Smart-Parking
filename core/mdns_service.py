"""
Local mDNS (.local) Domain Advertiser for Raspberry Pi 5 Smart Parking.
Publishes a friendly local domain (e.g., smartparking.local) over LAN using:
  1. Python `zeroconf` library (if installed)
  2. `avahi-publish` CLI (if available on Raspberry Pi OS)
  3. Falls back cleanly to native `avahi-daemon` hostname (`<hostname>.local`).
"""

import atexit
import shutil
import socket
import subprocess
from typing import List, Optional


def get_primary_lan_ip() -> Optional[str]:
    """Return the primary non-loopback LAN IPv4 address of this machine."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass

    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    # Fallback via active network interfaces (works even on pure offline LAN without default gateway)
    try:
        import psutil

        for iface_addrs in psutil.net_if_addrs().values():
            for addr in iface_addrs:
                if addr.family == socket.AF_INET:
                    ip = addr.address
                    if ip and not ip.startswith(("127.", "169.254.")):
                        return ip
    except Exception:
        pass
    return None


def get_system_local_domain() -> str:
    """Return the native Avahi mDNS domain for this host (e.g. badatRaspPi5.local)."""
    host = socket.gethostname().split(".")[0]
    return f"{host}.local"


class LocalMDNSService:
    """Manages optional mDNS advertisement for a custom .local hostname."""

    def __init__(self, domain: str = "smartparking.local", port: int = 5000, use_https: bool = False):
        self.domain = domain.strip().lower().rstrip(".")
        if not self.domain.endswith(".local"):
            self.domain = f"{self.domain}.local"
        self.port = int(port)
        self.use_https = bool(use_https)
        self.lan_ip = get_primary_lan_ip()

        self._zeroconf = None
        self._service_info = None
        self._avahi_proc: Optional[subprocess.Popen] = None
        self.active_backend: str = "system-hostname"

    def start(self) -> str:
        """Start advertising the custom .local domain. Returns active backend name."""
        if not self.lan_ip:
            print("[mDNS] No LAN IPv4 detected; skipping custom mDNS advertisement.")
            return self.active_backend

        # 1. Prefer Python zeroconf if installed (works without root or extra daemons)
        try:
            from zeroconf import ServiceInfo, Zeroconf

            svc_type = "_https._tcp.local." if self.use_https else "_http._tcp.local."
            svc_name = f"Smart Parking Pi5.{svc_type}"
            self._service_info = ServiceInfo(
                svc_type,
                svc_name,
                addresses=[socket.inet_aton(self.lan_ip)],
                port=self.port,
                properties={"path": "/", "scheme": "https" if self.use_https else "http"},
                server=f"{self.domain}.",
            )
            self._zeroconf = Zeroconf()
            self._zeroconf.register_service(self._service_info)
            self.active_backend = "zeroconf"
            atexit.register(self.stop)
            print(f"[mDNS] Advertising '{self.domain}' -> {self.lan_ip} via Python zeroconf.")
            return self.active_backend
        except ImportError:
            pass
        except Exception as e:
            print(f"[mDNS] zeroconf registration skipped: {e}")

        # 2. Fallback to avahi-publish CLI if installed
        avahi_bin = shutil.which("avahi-publish") or shutil.which("avahi-publish-address")
        if avahi_bin:
            try:
                cmd = [avahi_bin, "-a", "-R", self.domain, self.lan_ip]
                self._avahi_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.active_backend = "avahi-publish"
                atexit.register(self.stop)
                print(f"[mDNS] Advertising '{self.domain}' -> {self.lan_ip} via avahi-publish.")
                return self.active_backend
            except Exception as e:
                print(f"[mDNS] avahi-publish failed: {e}")

        # 3. Native Avahi hostname fallback (<hostname>.local)
        sys_domain = get_system_local_domain()
        self.active_backend = "system-hostname"
        print(
            f"[mDNS] Native Avahi hostname available: '{sys_domain}' -> {self.lan_ip}. "
            f"(Run './setup_mdns_https.sh' or 'pip install zeroconf' to also advertise '{self.domain}')"
        )
        return self.active_backend

    def get_access_urls(self) -> List[str]:
        """Return list of human-friendly LAN URLs to display on startup."""
        scheme = "https" if self.use_https else "http"
        urls: List[str] = []
        sys_domain = get_system_local_domain()

        if self.active_backend in ("zeroconf", "avahi-publish") or self.domain == sys_domain.lower():
            urls.append(f"{scheme}://{self.domain}:{self.port}")
        if sys_domain.lower() != self.domain:
            urls.append(f"{scheme}://{sys_domain}:{self.port}")
        if self.lan_ip:
            urls.append(f"{scheme}://{self.lan_ip}:{self.port}")
        return urls

    def stop(self) -> None:
        """Stop mDNS advertisements cleanly."""
        if self._zeroconf is not None:
            try:
                if self._service_info is not None:
                    self._zeroconf.unregister_service(self._service_info)
                self._zeroconf.close()
            except Exception:
                pass
            self._zeroconf = None
            self._service_info = None

        if self._avahi_proc is not None:
            try:
                self._avahi_proc.terminate()
                self._avahi_proc.wait(timeout=1.0)
            except Exception:
                pass
            self._avahi_proc = None

#!/usr/bin/env python3
"""
ImgCSE Standalone Local Runner
Launches the 100% on-device web app and displays local network IP + terminal QR code
so you can open it on your phone/tablet/laptop without installing anything!
"""

import http.server
import socketserver
import webbrowser
import socket
import sys
import os

PORT = 8000
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

def get_local_ip():
    """Finds the primary local LAN IP address."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Doesn't actually send packets, just determines the routing interface
        s.connect(('10.255.255.255', 1))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)
    
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        super().end_headers()

    def log_message(self, format, *args):
        # Clean quiet logging
        pass

def print_ascii_qr(text):
    """Attempts to print terminal ASCII QR code if qrcode package is available."""
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(text)
        qr.make()
        qr.print_ascii(invert=True)
    except ImportError:
        pass

def main():
    local_ip = get_local_ip()
    local_url = f"http://localhost:{PORT}"
    network_url = f"http://{local_ip}:{PORT}"

    print("=" * 70)
    print("  🎞️  Image Classification Suggestion Enhancement Engine")
    print("=" * 70)
    print(f"\n  💻 On this computer:  \033[1;36m{local_url}\033[0m")
    print(f"  📱 On your phone/Wi-Fi: \033[1;32m{network_url}\033[0m")
    print("=" * 70)

    # Print QR code if qrcode is available
    print("\n  Scan with your smartphone camera to open on mobile:")
    print_ascii_qr(network_url)
    print("-" * 60)
    print("  Press Ctrl+C to stop server.\n")

    # Auto-open desktop browser
    try:
        webbrowser.open(local_url)
    except Exception:
        pass

    # Start server
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n  Shutting down ImgCSE server. Goodbye! 👋\n")
            sys.exit(0)

if __name__ == "__main__":
    main()

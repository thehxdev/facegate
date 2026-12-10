#!/usr/bin/env python3
"""Serve the MJPEG stream from libcamera-vid over HTTP (stdlib only).

Replaces the `ffmpeg -f mjpeg -i - -c copy -f mpjpeg -listen 1` hop, which on
this Pi (ffmpeg 4.3) intermittently never opens its listen socket: the mjpeg
demuxer keeps rescanning a partial first frame, so the process streams forever
without ever binding the port.

Usage:  libcamera-vid ... -o - | python3 mjpeg_server.py [port] [bind]

Contract kept from the ffmpeg version: HTTP multipart/x-mixed-replace on
/stream.mjpg, loopback by default. Unlike ffmpeg -listen 1 this serves any
number of clients, and a client disconnect never kills the sender.
"""
import socket
import sys
import threading
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8095
BIND = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"
IDLE_TIMEOUT = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"

_clients = []
_lock = threading.Lock()
_last_frame = [time.monotonic()]


def idle_watchdog():
    """Exit when the camera stops producing, so the supervisor restarts it.

    The listen socket is bound before the first frame, so a bound port no
    longer proves the pipeline is alive; the frame timestamp does.
    """
    while True:
        time.sleep(1.0)
        if time.monotonic() - _last_frame[0] > IDLE_TIMEOUT:
            sys.stderr.write("[mjpeg] no frames for %.0fs; exiting\n" % IDLE_TIMEOUT)
            sys.stderr.flush()
            sys.stdout.close()
            sys.exit(1)


def serve(conn):
    try:
        req = b""
        while b"\r\n\r\n" not in req and len(req) < 4096:
            data = conn.recv(1024)
            if not data:
                conn.close()
                return
            req += data
        if not (req.startswith(b"GET ") or req.startswith(b"HEAD ")):
            conn.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            conn.close()
            return
        if req.startswith(b"HEAD "):
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace;"
                         b" boundary=frame\r\n\r\n")
            conn.close()
            return
        conn.sendall(b"HTTP/1.1 200 OK\r\n"
                     b"Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
                     b"Cache-Control: no-cache, no-store\r\n"
                     b"Connection: close\r\n\r\n")
        with _lock:
            _clients.append(conn)
        sys.stderr.write("[mjpeg] client connected (%d total)\n" % len(_clients))
    except OSError:
        try:
            conn.close()
        except OSError:
            pass


def broadcast(part):
    dead = []
    with _lock:
        targets = list(_clients)
    for c in targets:
        try:
            c.sendall(part)
        except OSError:
            dead.append(c)
    if dead:
        with _lock:
            for c in dead:
                if c in _clients:
                    _clients.remove(c)
                    try:
                        c.close()
                    except OSError:
                        pass
        sys.stderr.write("[mjpeg] %d client(s) dropped\n" % len(dead))


def acceptor(srv):
    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            return
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=serve, args=(conn,), daemon=True).start()


def frames(stream):
    buf = b""
    while True:
        chunk = stream.read(65536)
        if not chunk:
            return
        buf += chunk
        while True:
            start = buf.find(SOI)
            if start < 0:
                buf = buf[-1:]
                break
            end = buf.find(EOI, start + 2)
            if end < 0:
                buf = buf[start:]
                break
            yield buf[start:end + 2]
            buf = buf[end + 2:]


def main():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((BIND, PORT))
    srv.listen(8)
    sys.stderr.write("[mjpeg] listening on %s:%d\n" % (BIND, PORT))
    threading.Thread(target=acceptor, args=(srv,), daemon=True).start()
    threading.Thread(target=idle_watchdog, daemon=True).start()

    count = 0
    for frame in frames(sys.stdin.buffer):
        count += 1
        _last_frame[0] = time.monotonic()
        if count == 1:
            sys.stderr.write("[mjpeg] first frame %d bytes\n" % len(frame))
        header = (b"--frame\r\nContent-Type: image/jpeg\r\n"
                  b"Content-Length: %d\r\n\r\n" % len(frame))
        broadcast(header + frame + b"\r\n")


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, KeyboardInterrupt):
        pass

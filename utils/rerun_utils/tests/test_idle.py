"""An on-demand bridge ends once nobody watches: viewers are the connections established to its gRPC port."""

from __future__ import annotations

import socket
from pathlib import Path

from rerun_utils.idle import IdleWatch, viewer_count

HEADER = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"


def _row(local_port: int, remote_port: int, state: str) -> str:
    return f"   0: 0100007F:{local_port:04X} 0100007F:{remote_port:04X} {state} 00000000:00000000 00:00000000 00000000  1000        0 1 1\n"


def test_only_connections_established_to_the_port_are_viewers(tmp_path: Path) -> None:
    tcp, tcp6 = tmp_path / "tcp", tmp_path / "tcp6"
    tcp.write_text(HEADER + _row(9876, 0, "0A") + _row(9876, 51000, "01") + _row(51000, 9876, "01") + _row(9876, 51001, "06") + _row(9090, 51002, "01"))
    tcp6.write_text(HEADER + _row(9876, 51003, "01"))
    assert viewer_count(9876, (tcp, tcp6, tmp_path / "missing")) == 2
    assert viewer_count(9877, (tcp, tcp6)) == 0


def test_a_live_connection_counts_until_it_closes() -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert viewer_count(port) == 0
        client = socket.create_connection(("127.0.0.1", port))
        accepted, _ = server.accept()
        assert viewer_count(port) == 1
        client.close()
        accepted.close()
        assert viewer_count(port) == 0


def test_idle_counts_from_the_start_and_from_the_last_viewer() -> None:
    now = [0.0]
    viewers = [0]
    watch = IdleWatch(lambda: viewers[0], timeout_s=30.0, clock=lambda: now[0])
    now[0] = 29.0
    assert not watch.idle()
    viewers[0] = 1
    now[0] = 100.0
    assert not watch.idle()
    viewers[0] = 0
    now[0] = 129.0
    assert not watch.idle()
    now[0] = 130.0
    assert watch.idle()

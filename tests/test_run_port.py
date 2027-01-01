import socket

from run import already_running


def test_a_busy_port_is_noticed():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert already_running(port)
    assert not already_running(port)

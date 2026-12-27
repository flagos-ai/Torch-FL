# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Retain exported device allocations until the receiving storage closes its lease."""

import selectors
import socket
import threading


_lock = threading.Lock()
_pending = []
_writer = None


def keep_until_closed(monitor, allocation):
    global _writer
    with _lock:
        if _writer is None:
            reader, _writer = socket.socketpair()
            reader.setblocking(False)
            _writer.setblocking(False)
            threading.Thread(target=_watch, args=(reader,), daemon=True).start()
        _pending.append((monitor, allocation))
        try:
            _writer.send(b"\0")
        except BlockingIOError:
            # The watcher already has a pending wakeup.
            pass


def _watch(wakeup):
    with selectors.DefaultSelector() as selector:
        selector.register(wakeup, selectors.EVENT_READ)
        while True:
            for key, _ in selector.select():
                if key.fileobj is wakeup:
                    with _lock:
                        try:
                            while wakeup.recv(4096):
                                pass
                        except BlockingIOError:
                            pass
                        for monitor, allocation in _pending:
                            selector.register(monitor, selectors.EVENT_READ, allocation)
                        _pending.clear()
                    # Avoid retaining the most recently registered allocation in
                    # this loop's locals after its selector entry is removed.
                    monitor = allocation = None
                else:
                    # The peer sends no data. Readability means the last peer
                    # descriptor was closed by the receiver or by process exit.
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
            # Selector keys themselves hold the allocations through key.data.
            key = None

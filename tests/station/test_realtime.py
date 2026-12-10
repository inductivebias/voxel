"""Jog control must not replay stale stick positions behind slow hardware."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import pytest
from rigup.wire import pack

from vxl.web.realtime import Realtime, StageJogUpdate

if TYPE_CHECKING:
    from fastapi import WebSocket

    from vxl.station import Station


@pytest.mark.parametrize("release_stick", [False, True])
async def test_slow_jog_coalesces_updates_and_stops_on_disconnect(release_stick):
    incoming = asyncio.Queue()
    started, release, stopped, drained = (asyncio.Event() for _ in range(4))
    disconnected = asyncio.Event()
    calls = []
    session_id = uuid4()

    async def jog_stage(velocity):
        calls.append(velocity)
        if len(calls) == 1:
            started.set()
            await release.wait()
        if velocity == (0, 0, 0):
            stopped.set()

    @asynccontextmanager
    async def instrument(_session_id):
        yield SimpleNamespace(jog_stage=jog_stage)

    class Socket:
        async def receive(self):
            if incoming.empty():
                drained.set()
            message = await incoming.get()
            if message["type"] == "websocket.disconnect":
                disconnected.set()
            return message

    def send(v):
        incoming.put_nowait(
            {
                "type": "websocket.receive",
                "bytes": pack(StageJogUpdate(action="stage.jog", session_id=session_id, velocity=(v, 0, 0))),
            }
        )

    realtime = Realtime.__new__(Realtime)
    realtime._station = cast("Station", SimpleNamespace(instrument=instrument))
    receiver = asyncio.create_task(realtime._receive(cast("WebSocket", Socket())))
    try:
        send(0.1)
        await asyncio.wait_for(started.wait(), 1)
        drained.clear()
        send(0.2)
        send(0.3)
        if release_stick:
            send(0)
        await asyncio.wait_for(drained.wait(), 1)
        if not release_stick:
            incoming.put_nowait({"type": "websocket.disconnect"})
            await asyncio.wait_for(disconnected.wait(), 1)
        release.set()
        await asyncio.wait_for(stopped.wait(), 1)
        assert calls == [(0.1, 0, 0), (0, 0, 0)]
        if release_stick:
            incoming.put_nowait({"type": "websocket.disconnect"})
        await asyncio.wait_for(receiver, 1)
        assert calls[-1] == (0, 0, 0)
    finally:
        release.set()
        if not receiver.done():
            receiver.cancel()
        await asyncio.gather(receiver, return_exceptions=True)

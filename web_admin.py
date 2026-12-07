"""FastAPI + WebSocket Web Admin Panel for AnimeVoiceBot Discord Selfbot."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
import threading
import time
import webbrowser

from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

from bot_controller import BASE_DIR, BotController

logger = logging.getLogger("web-admin")
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="AnimeVoiceBot Admin Panel")
controller = BotController()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
async def get_state() -> JSONResponse:
    return JSONResponse(controller.get_snapshot())


@app.post("/api/config")
async def update_config(payload: dict = Body(...)) -> JSONResponse:
    cfg = controller.update_config(payload)
    return JSONResponse({"ok": True, "config": controller.get_snapshot()["config"]})


@app.post("/api/action/start")
async def action_start() -> JSONResponse:
    controller.start_discord()
    return JSONResponse({"ok": True})


@app.post("/api/action/stop")
async def action_stop() -> JSONResponse:
    controller.stop_discord()
    return JSONResponse({"ok": True})


@app.post("/api/action/join")
async def action_join() -> JSONResponse:
    if not controller.bot_running:
        controller.start_discord()
    else:
        controller.reconnect_vc()
    return JSONResponse({"ok": True})


@app.post("/api/action/leave")
async def action_leave() -> JSONResponse:
    controller.disconnect_vc()
    return JSONResponse({"ok": True})


@app.post("/api/action/interrupt")
async def action_interrupt() -> JSONResponse:
    controller.stop_speaking(mark_interrupted=False)
    return JSONResponse({"ok": True})


@app.post("/api/action/clear")
async def action_clear() -> JSONResponse:
    controller.clear_history()
    return JSONResponse({"ok": True})


@app.post("/api/action/promo")
async def action_promo() -> JSONResponse:
    controller.trigger_promo_now()
    return JSONResponse({"ok": True})


@app.post("/api/action/say")
async def action_say(payload: dict = Body(...)) -> JSONResponse:
    text = str(payload.get("text", "")).strip()
    if text:
        controller.say_manual(text)
    return JSONResponse({"ok": True})


@app.post("/api/action/chat")
async def action_chat(payload: dict = Body(...)) -> JSONResponse:
    text = str(payload.get("text", "")).strip()
    if text:
        controller.send_vc_chat_text(text)
    return JSONResponse({"ok": True})


@app.post("/api/action/dm")
async def action_dm(payload: dict = Body(...)) -> JSONResponse:
    uid = str(payload.get("user_id", "")).strip()
    name = str(payload.get("name", uid)).strip()
    if uid.isdigit():
        controller._schedule_dm_invite(int(uid), name, "Ручная отправка из админ-панели", force=True)
        return JSONResponse({"ok": True})
    return JSONResponse({"ok": False, "error": "Invalid user_id"}, status_code=400)


@app.websocket("/ws")
async def ws_state(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(controller.get_snapshot())
            await asyncio.sleep(0.18)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="AnimeVoiceBot Discord Selfbot & Web Admin")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    logger.info("Админ-панель запущена: %s", url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

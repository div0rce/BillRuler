"""BillRuler: measure things on a table with a bill or a card as the ruler.

    python bill.py iphone      live, with the iPhone as the camera
    python bill.py camera      live, with the default camera
    python bill.py photo.jpg   one photo

This file opens the camera and the window. live.py does the tracking in its own thread and
screen.py draws, so the picture stays smooth even while a frame is being worked on.
"""
import faulthandler
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import cv2 as cv
import numpy as np
from finder import detect
from guide import Guide
from lines import follow, measure, objects, reacquire, relocate, remember, smooth_boxes
from live import Live
from screen import Screen, framing, overhead, render
from tracker import bill_plane, extract, ref, size, stabilize


LEFT, RIGHT = (63234, 2, 65361), (63235, 3, 65363)  # arrow keys on a Mac, then on Linux


def in_front():
    """Is this window the one in use? Starting again would pull you out of a full-screen video."""
    if sys.platform != "darwin":
        return True
    front = subprocess.run("lsappinfo info -only pid $(lsappinfo front)", shell=True, capture_output=True, text=True)
    return front.stdout.strip() == f'"pid"={os.getpid()}'


def saved_change(started):
    """True if our code was saved after we started and every file still parses."""
    files = list(Path(__file__).parent.glob("*.py"))
    if max(file.stat().st_mtime for file in files) <= started:
        return False
    try:
        for file in files:
            compile(file.read_text(), str(file), "exec")
        return True
    except (SyntaxError, ValueError):
        return False  # half-finished edit, keep the old code running


class Camera:
    """Reads frames in the background so the window always shows the newest one.

    Without this, frames queue up while we compute and the picture falls behind.
    """

    def __init__(self, *source):
        self.source, self.frame, self.fresh, self.running = source, None, threading.Event(), True
        self.open()  # macOS wants the first open on the main thread
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def open(self):
        self.video = cv.VideoCapture(*self.source)
        # Ask for the full 4:3 picture. The usual 16:9 video cuts off the top and bottom.
        self.video.set(cv.CAP_PROP_FRAME_WIDTH, 1920)
        self.video.set(cv.CAP_PROP_FRAME_HEIGHT, 1440)

    def loop(self):
        while self.running:
            ok, frame = self.video.read()
            if ok:
                self.frame = frame
                self.fresh.set()
            else:
                # The phone dropped out. Keep trying to open it again.
                self.video.release()
                time.sleep(1)
                self.open()
        self.video.release()

    def read(self):
        """Wait up to 20 seconds for a frame we have not used yet."""
        ok = self.fresh.wait(20)
        self.fresh.clear()
        return ok, self.frame

    def release(self):
        self.running = False
        self.thread.join(3)


def open_camera(path):
    if path == "camera":
        return Camera(0)
    devices = cv.videoio_registry.enumerateDevices(cv.CAP_AVFOUNDATION)
    phone = next((d for d in devices if "iPhone" in d.cam_name), None)
    if phone is None:
        sys.exit("iPhone unavailable. Check Continuity Camera and reconnect.")
    print("Opening", phone.cam_name, flush=True)
    return Camera(phone.cam_idx, phone.backend)


def save_photo(raw):
    """Keep a photo for COLMAP, which needs one scene from several positions."""
    folder = Path(__file__).with_name("captures")
    folder.mkdir(exist_ok=True)
    file = folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() // 1000000 % 1000:03}.png"
    print("Saved" if cv.imwrite(str(file), raw) else "Could not save", file, flush=True)


def quit_app(live, code):
    """Let go of the camera and stop, even if a background network is still busy."""
    faulthandler.cancel_dump_traceback_later()
    threading.Timer(4, os._exit, [code]).start()
    live.stop()
    cv.destroyAllWindows()
    os._exit(code)


def run(path):
    """Show the newest result about 60 times a second and handle the mouse and the keys."""
    camera = photo = None
    if path in ("iphone", "camera"):
        camera = open_camera(path)
    else:
        photo = cv.imread(path)
        if photo is None:
            sys.exit("Cannot read photo")
    live, screen = Live(camera, photo), Screen()
    guide = Guide(screen, live)
    buttons = {"Back": lambda: guide.move(-1), "Skip": lambda: guide.move(1), "Close": guide.toggle}

    def mouse(event, x, y, flags, data):
        spot = screen.mouse(event, x, y, flags)
        if isinstance(spot, str) and spot in buttons:
            buttons[spot]()
        elif isinstance(spot, str):
            live.ask(live.use, spot)
        elif isinstance(spot, list):
            live.ask(live.paint, spot)
        elif spot is not None:
            live.ask(live.click, spot)

    title = "BillRuler"
    cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(title, mouse)
    started = checked = time.time()
    while live.thread.is_alive():
        begin = time.time()
        # If this loop or the camera hangs for about 8 seconds, stop, so that Webcam.command starts us again.
        if not camera or live.paused or begin - live.beat < 3:
            faulthandler.dump_traceback_later(5, exit=True)
        if live.now:
            guide.watch(live.now)
            if screen.draw(live.now, live.now.note or guide.note()):
                cv.imshow(title, screen.canvas)
        if live.album:
            # Enough photos. Compare the methods in their own program, so this window keeps running.
            subprocess.Popen([sys.executable, str(Path(__file__).with_name("compare.py")), str(live.album)])
            live.album, guide.photos_done = None, True
        # Reload when one of our files was saved, but wait until this window is in use.
        if camera and begin - checked > .5:
            checked = begin
            if saved_change(started) and in_front():
                quit_app(live, 3)  # Webcam.command starts the new version
        key = cv.waitKeyEx(max(1, int(1000 * (begin + 1/60 - time.time()))))
        if key in (27, ord("q")) or live.now and cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
            break
        if key == 32:
            live.ask(live.pause)
        if key == ord("c"):
            live.ask(live.switch)
        for letter, mode in (("l", "lines"), ("o", "object"), ("p", "paint")):
            if key == ord(letter):
                live.ask(live.use, mode)
        if key in (8, 127):  # backspace
            live.ask(live.undo)
        if key == ord("r"):
            live.ask(live.reset)
        if ord("1") <= key <= ord("3"):
            screen.enlarge(("camera", "overhead", "table")[key - ord("1")])
        if key == ord("s"):
            screen.spin = not screen.spin
        if key == ord("d"):
            screen.data = not screen.data
            screen.stale = True
        if key == ord("h"):
            screen.help = not screen.help
        if key == ord("v") and live.raw is not None:
            save_photo(live.raw)
        if key == ord("m") and camera:
            live.ask(live.photograph)
        if key == ord("g"):
            guide.toggle()
        if key in RIGHT:
            guide.move(1)
        if key in LEFT:
            guide.move(-1)
    if live.problem:
        raise live.problem
    quit_app(live, 0)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("ruler.jpg")))

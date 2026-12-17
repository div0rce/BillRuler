#!/bin/zsh
# Watchdog: keeps the app running. Only Q or closing the window ends it.
# bill.py stops with 3 when its code was saved, and with another number when it crashed or froze.
cd "$0:h"
# Two copies would fight over the camera, so close an older one first.
for old in $(pgrep -f "^/bin/zsh .*Webcam.command$"); do [[ $old != $$ ]] && kill $old; done
pkill -f "Python bill.py iphone$"
until .venv/bin/python bill.py iphone; do
  if [[ $? == 3 ]]; then
    echo "Code changed. Starting the new version"
  else
    echo "Stopped. Check the iPhone connection and Terminal camera access. Trying again..."
    sleep 2
  fi
done

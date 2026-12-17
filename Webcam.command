#!/bin/zsh
cd "$0:h"
# Pressing Q ends the app normally. If it stops for any other reason, start it again.
until .venv/bin/python bill.py iphone; do
  echo "Stopped. Check the iPhone connection and Terminal camera access. Trying again..."
  sleep 3
done

#!/bin/zsh
cd "$0:h"
.venv/bin/python bill.py camera || {
  read "answer?Allow camera access for Terminal, then press Return to retry."
  .venv/bin/python bill.py camera
}

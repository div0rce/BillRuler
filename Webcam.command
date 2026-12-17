#!/bin/zsh
cd "$0:h"
.venv/bin/python bill.py iphone || {
  read "answer?Check iPhone connection and Terminal camera access, then press Return to retry."
  .venv/bin/python bill.py iphone
}

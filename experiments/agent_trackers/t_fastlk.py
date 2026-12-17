"""Baseline with one refine pass instead of two while following. No new library."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import flowtrack as f
class Tracker(f.Tracker): passes=int(os.getenv('PASSES',1)); from_raw=os.getenv('RAW')=='1'

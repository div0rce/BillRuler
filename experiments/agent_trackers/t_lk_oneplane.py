"""Baseline flow, but one homography for the whole bill (what WOFT and HDN assume)."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import flowtrack as f
class Tracker(f.Tracker): fit=staticmethod(f.one_plane)

"""Shared pieces for comparing person trackers on any classroom video (see tools/compare_engines.py).

video_io  read and write video through ffmpeg      camera  is the camera fixed or moving?
moments   find the hard parts of a video           table   track tables, label maps, double numbers
score     compare numbers with hand-made marks     report  pictures and videos a person can check
engines   SAM 3, SAM 2.1 and the current tracker (needs torch; imported only when used)

Everything except engines needs only numpy, pandas, pillow and the ffmpeg / ffprobe programs.
Numbers are anonymous and exist within one video: no face recognition, no names, no appearance vectors on disk.
"""

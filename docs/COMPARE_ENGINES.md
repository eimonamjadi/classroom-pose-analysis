# Which tracker keeps one number per person?

The comparison runs three trackers on your own videos: the **current tracker** (`run_classroom.py`), **SAM 2.1** and
**SAM 3**. It finds the hard parts of each video by itself (people lean across each other, get covered, sit close
together), adds one calm part as a check, and lets every tracker follow the people there.

**The two SAM trackers have not been run on a graphics card yet.** Speed, memory use and quality are unknown until the
first run. People only get numbers. There is no face recognition, there are no names, and no video leaves your computer or
your own Google Drive.

## Run it

**On Google Colab (easiest):** open
[cloud/compare_engines_on_colab.ipynb](https://colab.research.google.com/github/eimonamjadi/classroom-pose-analysis/blob/sam3-rebuild/cloud/compare_engines_on_colab.ipynb)
and follow the steps. The results are in the folder `classroom_comparison` in your Drive. To ask for help, share
`results.md` and `log.txt` from there. They contain no pictures, only the names of your video files.

**On a computer with an NVIDIA graphics card:**

```bash
pip install -r requirements.txt "transformers[kernels]==5.27.1"
hf auth login        # once, for SAM 3. First ask for access at https://huggingface.co/facebook/sam3
python tools/compare_engines.py --videos my_videos/ --out comparison/ --quick      # short test of the set-up
python tools/compare_engines.py --videos my_videos/ --out comparison/
```

| Option | Meaning |
|---|---|
| `--engines current,sam2,sam3` | which trackers |
| `--windows 5-15,20-35` | these parts (seconds) instead of the automatic ones |
| `--moments 4` | how many hard parts per video, 12 seconds each |
| `--minutes 10` | use only the first 10 minutes. The current tracker always goes through all of it, so set this for long videos |
| `--truth folder` | where your `<video>_truth.csv` files are (see below) |

If it stops half way, start it again with the same options. Finished pieces are kept, failed ones are tried again.

## What you get

| File | What it is |
|---|---|
| `results.md` | the summary. Start here |
| `<video>/part1_.../side_by_side.mp4` | all trackers next to each other. The best way to see mistakes |
| `<video>/part1_.../sam3/strips.jpg` | one row of small pictures per number. The person in a row changes: a mix-up. The same person in two rows: a number too many |
| `<video>/part1_.../sam3/video.mp4` | one tracker, larger |
| `<video>/part1_.../sam3/sam3.csv`, `labels/` | the boxes, and which pixels belong to which number (SAM only) |
| `<video>/start_marking.csv` | a start for marking people by hand |
| `log.txt` | everything that happened, with full error texts |
| `all_results.zip` | all of this in one file. Large videos may be left out. **It contains pictures of the people in your videos** |

## Hints are not scores

Without your help the program cannot know who is who. So it only counts things that often go with mistakes: many numbers
for few people, numbers that start in the middle of the picture, numbers that are gone after a second. A person who walks
in through a door also starts a number, and a tracker that misses people uses fewer numbers. **Watch the videos before you
trust a number.** For real scores, mark the people.

## Mark the people, then get scores

1. Download [tools/mark_people.html](../tools/mark_people.html) (on GitHub: *Download raw file*) and open it with a
   double click. It works without internet and sends nothing.
2. Choose the video. As the earlier file, choose `start_marking.csv` of that video. It fills in the parts and puts a dot on
   every head. **Check every dot at every moment.** A mistake that you leave in counts as the truth.
3. Mark **everybody** in the picture, also the teacher and people at the back. Press *Save file*. You get
   `<video>_truth.csv`.
4. Put that file next to the video and run the comparison again (on Colab: steps 1, 2 and 4). No tracker has to run again.
   `results.md` now shows real scores.

You can also score any table yourself. Give the parts, because SAM starts at number 1 again in each part:

```bash
python tools/score_ids.py class_truth.csv comparison/class/part1_65-77s/sam3/sam3.csv comparison/class/part1_65-77s/current/current.csv --windows 65-77
```

It tells you how many extra numbers there were, how often a person's number changed to a wrong one, and the overall match
(100% = everybody had one and the same number all the time).

## File formats

- **Truth**, `<video>_truth.csv`: `t,person,x,y,state`. One row per person per marked second. `x,y` is the middle of the
  head in pixels of the full-size picture. `state` is `visible`, `hidden` (in the room, head covered) or `away`.
- **Tracks**, `sam3.csv` and so on: `t,frame,id,x1,y1,x2,y2,score,area`. `t` is seconds from the start of the video, `area`
  the visible pixels of the person (empty without masks). The current tracker adds face points.
- **Label maps**, `labels/t_000012.300.png`: 16-bit grey pictures, one per second. The value of a pixel is the number of
  the person there, 0 is nobody. `labels/index.json` has the times and the sizes.

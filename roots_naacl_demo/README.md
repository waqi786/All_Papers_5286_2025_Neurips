# ROOTS: NAACL 2027 system demonstration (paper, viewer update, video)

ROOTS (Ratings Over Organized Topic Sentences) is the new name of the system in the demo paper.
This folder holds everything for the revision requested by Prof. Haw-Shiuan Chang.

| Folder | What is inside |
|---|---|
| `paper/` | Overleaf-ready LaTeX source (`main.tex`, style files, bibliography, prompts, figures) and the compiled `ROOTS_NAACL_demo.pdf`. Upload the folder (or the zip made from it) to Overleaf and compile with pdfLaTeX. Figures 1, 3 and 5 are TikZ inside `main.tex`. |
| `viewer/` | Updated viewer (`index.html`). Only change: in the Details tab, the edge of each box on the path to the root now has the colour of that node on the map (for the current colour field), with one line of explanation above the path. |
| `video/` | New demo video (`ROOTS_demo_video.mp4`, 1920x1080, burned-in captions, `captions.srt`) and the scripts that made it: `lines.py` (narration), `tts.py` (Kokoro TTS, American English voice `am_michael`), `record.py` (Playwright + Chrome screencast), `assemble.py` (ffmpeg, captions). |
| `figure_scripts/` | Scripts that captured and composed Figure 4 (the six-panel walkthrough) from the updated viewer. |

Main changes in the paper (following Prof. Chang's comments): new name and title, general open-source tool framing,
leaf-aware similarity (alpha = 0.5) as a method with its evaluation, top-1 area match with K = 41 and K = 165,
complexity of the sparse Blossom graph (E = 30, about 97x less matching work at 5k papers), clearer level-aware prompt,
new Figures 1, 3, 4 and 5, Figure 2 on page 2 with A-F marks, no DAG links, resumable run moved to the appendix.
The results of the pending intrusion test with text descriptions for the baselines will be added when the job finishes.

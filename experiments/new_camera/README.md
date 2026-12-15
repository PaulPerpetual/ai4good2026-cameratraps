# Target-camera label study (Section 4.5 and Appendix B)

How much do labelled bursts from a camera still help a classifier that has never seen that
camera? This side study answers that on five camera-wise folds of the 216 training cameras:
a classifier trained without any bursts from the held-out cameras is compared with one that
receives labelled bursts from them in place of an equal number of bursts from other cameras.
It is not part of the final pipeline. It used a linear softmax classifier on cached frozen
features and an unweighted average of scores over each burst, so its numbers are not
comparable with the test scores in the main README.

## Check the numbers

From the repository root, after `uv sync`:

~~~bash
uv run python experiments/new_camera/verify.py
~~~

It recomputes every number in the two tables of Section 4.5 and Appendix B, and the
label-budget, species-matched and validation results in Appendix B, from the saved
predictions in a few seconds on a CPU. Each number is compared with the value recorded when
the study was run and with the value in the paper.
Expect every row to be marked `OK`.

## Files

- `predictions/` holds the predicted class of every scored query photo for each setting, one
  column per model and one block of rows per repeat. Class indices follow
  `iwildcam.data.load_task().classes`; the true species are read from `data/metadata.csv.gz`.
  - `random_queries.csv.gz`: all seven encoder and input combinations, random-half queries.
  - `species_matched.csv.gz`: chronological queries with a 24 h buffer, DINOv2-L whole photos.
  - `label_budget.csv.gz`: up to 1, 8 and 32 labelled bursts per camera, DINOv2-L crops.
  - `validation.csv.gz`: the 30 validation cameras, up to eight random bursts per camera.
- `make_predictions.py` wrote these files from the original result folders.

The scripts that ran the study read features cached on the group's GPU node and are kept on
the `main` branch (`experiments/new_camera_cost`); they are not needed to check the numbers.

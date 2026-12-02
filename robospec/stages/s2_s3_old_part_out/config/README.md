# s2_s3_old_part_out config

- `s23_demo.json`: generated. Targets from a demo in object frames (grasp, pick path and station in the chamber
  frame, place station in the box frame, release wrist angle), written by `tools/s23_demo.py`.
  `part_in_hand_sim` in it is added by `robospec_sim/s2_s3_old_part_out/s23_grip_calib.py --write`.
- `model/`: not used by this stage (it is scripted). An ACT baseline trained on the s23 demos
  (`piuslim373/ecm2027_s23_part_to_box`), for comparison: `python -m robospec.tools.fetch_models --stage
  s2_s3_old_part_out`. In earlier tests its grasp point on the handle varied by about 5 cm, and it broke when it
  started before the lid was fully open.

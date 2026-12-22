"""Turning a free-text question dataset into verified schema-v2 cases - no LLM.

  answers.py        a row's answer(s): answer_value, the answer text, or one per part
  text.py           clean the text, find quantities (number + unit) and cue words
  assignment.py     which symbol each number could be (per family of symbols)
  calculus_text.py  a function of time and its instant / interval
  stages.py         split multi-stage motion into phases
  solving.py        ReferenceSolver: the app's own constraints + solving engines
  case_builder.py   a solved reading -> schema-v2 case (program = solver's chain)
  converter.py      convert_row: screen, then try routes in order
  splits.py         stratified train / val / test

A case is kept only if the deterministic solver reproduces the dataset's answer.
CLI: python -m scripts.convert_question_dataset
"""

from calcmate.question_import.converter import convert_row, convert_row_all
from calcmate.question_import.solving import init_worker
from calcmate.question_import.splits import make_splits

__all__ = ["convert_row", "convert_row_all", "init_worker", "make_splits"]

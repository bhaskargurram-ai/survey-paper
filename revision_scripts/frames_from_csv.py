"""Rebuild the analysis frames (pickles) from the tracked CSV copies, so that the CPU analysis chain can run from a
fresh clone without the raw per-question runs. Pickles are not portable across pandas versions; the CSV copies are.

usage: python frames_from_csv.py FRAMES_DIR      (reads *.csv.gz, writes *.pkl beside them)
"""
import os, sys
import pandas as pd

D = sys.argv[1]
INT = {"e1_policy_frames": ["n_correct", "words", "chars"],
       "e1_reader_features": ["cb_gen_tokens", "cb_prompt_tokens", "signal_prompt_tokens", "signal_gen_tokens", "n_correct", "rag_tokens", "cb_tokens"]}
STR = {"e1_policy_frames": ["policy", "model", "dataset", "id", "answer", "label", "kind"],
       "e1_reader_features": ["model", "dataset", "id", "question", "cb_answer", "rag_answer", "gold"]}
for name in INT:
    # empty strings (for example an empty answer) are kept as empty strings; only numeric blanks become NaN
    df = pd.read_csv(os.path.join(D, name + ".csv.gz"), dtype={c: str for c in STR[name]}, keep_default_na=False, na_values={},
                     float_precision="round_trip", low_memory=False)
    for c in df.columns:
        if c in STR[name]:
            df[c] = df[c].astype(str)
        elif c in INT[name]:
            df[c] = df[c].astype("int64")
        else:
            df[c] = pd.to_numeric(df[c].replace("", float("nan")), errors="raise").astype("float64")
    df.to_pickle(os.path.join(D, name + ".pkl"))
    print(name, df.shape)

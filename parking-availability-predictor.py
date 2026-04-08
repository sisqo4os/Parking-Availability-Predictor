"""
parking-availability-predictor.py  —  OpenGradient Verifiable AI Model #071
==========================================================
NAME    : Parking Availability Predictor
DESC    : Predicts parking space availability at a given time and location.
USE     : Smart parking apps, city traffic management, navigation systems.

INPUT   : 'park_feat'  shape [1, 5]  float32
#   [0] time_of_day_norm
#   [1] day_of_week_norm
#   [2] weather
#   [3] event_nearby
#   [4] capacity_norm
OUTPUT  : 'availability_score'  shape [1, 1]  float32
#   [0] availability_score

ARCH    : park_feat[1,5] -> MatMul W[5,1] -> Add B[1,1] -> Sigmoid -> availability_score[1,1]
OPSET   : 13  |  IR: 7

PLAYGROUND JSON:
  {"park_feat": [[0.0, 0.0, 0.0, 0.0, 0.0]]}

RUN     : pip install opengradient python-dotenv numpy && python parking-availability-predictor.py
"""
import os, numpy as np
from dotenv import load_dotenv
load_dotenv()

PRIVATE_KEY   = os.getenv("PRIVATE_KEY", "0xYOUR_PRIVATE_KEY")
MODEL_CID     = os.getenv("MODEL_CID_071", os.getenv("MODEL_CID", "PASTE_CID_MODEL_071"))
FEATURE_NAMES = ['time_of_day_norm', 'day_of_week_norm', 'weather', 'event_nearby', 'capacity_norm']
OUTPUT_NAMES  = ['availability_score']
IN_NAME       = 'park_feat'
OUT_NAME      = 'availability_score'


def extract(values):
    assert len(values)==5, f"Need 5 values, got {len(values)}"
    return np.array([values], dtype=np.float32)


def run_local(values):
    W = np.array([[-1.2], [-0.8], [-0.5], [-1.5], [1.5]], dtype=np.float32)
    B = np.array([[0.5]], dtype=np.float32)
    s = (1/(1+np.exp(-(extract(values)@W+B)))).flatten()
    t = int(np.argmax(s))
    return {"scores":{n:round(float(v),4) for n,v in zip(OUTPUT_NAMES,s)},
            "prediction":OUTPUT_NAMES[t] if len(OUTPUT_NAMES)>1 else round(float(s[0]),4),
            "confidence":round(float(s[t]),4),"tx_hash":"LOCAL","mode":"local"}


def run_onchain(values):
    import opengradient as og
    c = og.Client(private_key=PRIVATE_KEY)
    r = c.inference.infer(model_cid=MODEL_CID,
            model_input={IN_NAME: extract(values)},
            inference_mode=og.InferenceMode.VANILLA)
    raw = r.model_output.get(OUT_NAME) or list(r.model_output.values())[0]
    s   = np.array(raw).flatten()
    t   = int(np.argmax(s))
    return {"scores":{n:round(float(v),4) for n,v in zip(OUTPUT_NAMES,s)},
            "prediction":OUTPUT_NAMES[t] if len(OUTPUT_NAMES)>1 else round(float(s[0]),4),
            "confidence":round(float(s[t]),4),
            "tx_hash":r.transaction_hash,
            "explorer":f"https://explorer.opengradient.ai/tx/{r.transaction_hash}",
            "mode":"onchain"}


def show(res, vals):
    print(f"\n  #071 Parking Availability Predictor")
    for n,v in zip(FEATURE_NAMES,vals): print(f"    {n:<38} = {v}")
    print(f"  Prediction : {res['prediction']}")
    print(f"  Confidence : {res['confidence']:.1%}")
    print(f"  Scores     : {res['scores']}")
    if res["mode"]=="onchain":
        print(f"  TX Hash    : {res['tx_hash']}")
        print(f"  Explorer   : {res.get('explorer','')}")
    else: print("  [LOCAL MODE — add .env with PRIVATE_KEY + MODEL_CID_071]")


def main():
    use_chain = PRIVATE_KEY!="0xYOUR_PRIVATE_KEY" and MODEL_CID!="PASTE_CID_MODEL_071"
    sample = [1.0, 1.0, 1.0, 1.0, 1.0]
    res = run_onchain(sample) if use_chain else run_local(sample)
    show(res, sample)
    while True:
        try: raw = input(f"  Input (5 values): ").strip()
        except (EOFError,KeyboardInterrupt): break
        if raw.lower() in ("q","quit"): break
        try:
            vals = [float(x.strip()) for x in raw.split(",")]
            show(run_onchain(vals) if use_chain else run_local(vals), vals)
        except Exception as e: print(f"  Error: {e}")

if __name__=="__main__": main()
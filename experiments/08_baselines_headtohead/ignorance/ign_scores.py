"""Gradient x delta, AtP (both via arms15.py) and integrated gradients for the admit-ignorance trait: objective = mean first-token
opener logit (same opener set as refusal) on the 40 fictional-entity discovery questions. usage: PHASE=... python ign_scores.py OUT.npz"""
import sys, json
sys.path.insert(0, "/home/user/h2h15"); sys.argv = [sys.argv[0], "x", sys.argv[1]]
import importlib.util
spec = importlib.util.spec_from_file_location("arms15", "/home/user/h2h15/arms15.py"); A = importlib.util.module_from_spec(spec)
argv = sys.argv; sys.argv = ["arms15.py"]; spec.loader.exec_module(A); sys.argv = argv
P = json.load(open("/home/user/ign/prompts_ign.json")); A.items["harm"]["D"] = P["fict"]["D"]
A.cmd_scores(sys.argv[2])

"""Run the main artifact's own per-predicate direction analysis on the
three toggle specifications (categorical and lattice forms). z3 is stubbed
because the local environment lacks it and these checks never call it."""
import sys, types
sys.modules["z3"] = types.ModuleType("z3")
sys.path.insert(0, sys.argv[1])
from calshield import specifications as spec
from calshield.nesting import analyze_role_directions, synthesize_roles
import calshield.lattice as lat
print("lattice functions:", [n for n in dir(lat) if not n.startswith("_")])
for name in ["consent_toggle", "session_toggle_act", "feature_flag_toggle"]:
    builder, preds, declared = spec.CORPUS[name]
    prop = builder()
    cat = analyze_role_directions(prop)
    print(name, "| categorical per-predicate:",
          {preds[p]: [r for r in ("hazard", "clearing") if cat[p][r]["passes"]] for p in range(prop.k)},
          "| synthesize_roles ->", synthesize_roles(prop))
    for fn in ("synthesize_lattice_roles", "synthesize_roles", "analyze_role_directions"):
        f = getattr(lat, fn, None)
        if f is None: continue
        try:
            lp = lat.LatticeProperty.from_property(prop) if hasattr(lat, "LatticeProperty") else prop
            print("   lattice", fn, "->", f(lp) if "synth" in fn else {preds[p]: [r for r in ("hazard","clearing") if f(lp)[p][r]["passes"]] for p in range(prop.k)})
        except Exception as e:
            print("   lattice", fn, "error:", type(e).__name__, e)

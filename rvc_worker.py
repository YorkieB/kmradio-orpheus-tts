"""Persistent RVC v2 inference worker (stdin/stdout JSON-lines) for /opt/rvc_venv."""

import json
import sys
from rvc_python.infer import RVCInference


def main() -> None:
    rvc = RVCInference(device="cuda:0")
    loaded_key = None

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            key = (req["model_path"], req.get("index_path", ""))
            if key != loaded_key:
                rvc.load_model(
                    req["model_path"],
                    version="v2",
                    index_path=req.get("index_path", ""),
                )
                loaded_key = key

            rvc.set_params(
                f0method=req.get("f0method", "rmvpe"),
                f0up_key=int(req.get("f0up_key", 0)),
                index_rate=float(req.get("index_rate", 0.30)),
                filter_radius=int(req.get("filter_radius", 3)),
                resample_sr=int(req.get("resample_sr", 0)),
                rms_mix_rate=float(req.get("rms_mix_rate", 0.25)),
                protect=float(req.get("protect", 0.45)),
            )
            rvc.infer_file(req["in_path"], req["out_path"])
            print(json.dumps({"ok": True}), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)


if __name__ == "__main__":
    main()

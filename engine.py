"""Orpheus 3B Multi-LoRA + SNAC 24kHz + FFmpeg stitching engine for KM Radio."""

import asyncio
import json
import os
import re
import subprocess
import tempfile
import uuid

import numpy as np
import soundfile as sf
import torch
from snac import SNAC
from transformers import AutoTokenizer
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
from vllm.engine.async_llm_engine import AsyncEngineDeadError
from vllm.lora.request import LoRARequest

BASE_MODEL = os.getenv("ORPHEUS_BASE_MODEL", "/runpod-volume/models/orpheus-3b-0.1-ft")
LORA_DIR = os.getenv("ORPHEUS_LORA_DIR", "/runpod-volume/loras")
RVC_DIR = os.getenv("ORPHEUS_RVC_DIR", "/runpod-volume/rvc")
SNAC_MODEL_PATH = os.getenv("SNAC_MODEL_PATH", "/runpod-volume/models/snac_24khz")
RVC_PYTHON = os.getenv("RVC_PYTHON", "/opt/rvc_venv/bin/python")
RVC_WORKER_SCRIPT = os.getenv("RVC_WORKER_SCRIPT", "/app/rvc_worker.py")

# Orpheus / Llama-3 SNAC special token IDs (aligned with train_orpheus.py)
BOS_ID = 128000            # START_OF_TEXT
EOT_ID = 128009            # END_OF_TEXT
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
START_OF_HUMAN = 128259
END_OF_HUMAN = 128260
START_OF_AI = 128261
END_OF_AI = 128262
AUDIO_CODE_BASE = 128266

PRESENTER_LORAS = {
    "sam_reid": (1, f"{LORA_DIR}/orpheus_sam_reid_lora", "sam_reid"),
    "holly_brooks": (2, f"{LORA_DIR}/orpheus_holly_brooks_lora", "tara"),
    "sarah_quinn": (3, f"{LORA_DIR}/orpheus_sarah_quinn_lora", "tara"),
}

PRESENTER_RVC = {
    "sam_reid": {
        "driver_presenter": "sam_reid",
        "model_path": f"{RVC_DIR}/sam_reid/sam_reid.pth",
        "index_path": f"{RVC_DIR}/sam_reid/sam_reid.index",
        "f0up_key": 0,
        "index_rate": 0.30,
        "protect": 0.50,
        "rms_mix_rate": 0.25,
        "filter_radius": 3,
    },
    "holly_brooks": {
        "driver_presenter": "holly_brooks",
        "model_path": f"{RVC_DIR}/holly_brooks/holly_brooks.pth",
        "index_path": f"{RVC_DIR}/holly_brooks/holly_brooks.index",
        "f0up_key": 0,
        "index_rate": 0.30,
        "protect": 0.50,
        "rms_mix_rate": 0.25,
        "filter_radius": 3,
    },
    "sarah_quinn": {
        "driver_presenter": "holly_brooks",
        "model_path": f"{RVC_DIR}/sarah_quinn/sarah_quinn.pth",
        "index_path": f"{RVC_DIR}/sarah_quinn/added_IVF1213_Flat_nprobe_1_sarah_quinn_v2.index",
        "f0up_key": 0,
        "index_rate": 0.30,
        "protect": 0.50,
        "rms_mix_rate": 0.25,
        "filter_radius": 3,
    },
    "jake_ellis": {
        "driver_presenter": "sam_reid",
        "model_path": f"{RVC_DIR}/jake_ellis/jake_ellis.pth",
        "index_path": f"{RVC_DIR}/jake_ellis/added_IVF1172_Flat_nprobe_1_jake_ellis_v2.index",
        "f0up_key": 0,
        "index_rate": 0.30,
        "protect": 0.50,
        "rms_mix_rate": 0.25,
        "filter_radius": 3,
    },
    "kate_morgan": {
        "driver_presenter": "holly_brooks",
        "model_path": f"{RVC_DIR}/kate_morgan/kate_morgan.pth",
        "index_path": f"{RVC_DIR}/kate_morgan/added_IVF1333_Flat_nprobe_1_kate_morgan_v2.index",
        "f0up_key": 0,
        "index_rate": 0.30,
        "protect": 0.50,
        "rms_mix_rate": 0.25,
        "filter_radius": 3,
    },
}

VERIFIED_PRESENTERS = set(PRESENTER_LORAS.keys()) | set(PRESENTER_RVC.keys())

UK_PRONUNCIATION_MAP = {
    r"\bWiddecombe\b": "Widd-uh-come",
    r"\bWidecombe\b": "Widd-uh-come",
    r"\bBicester\b": "Bis-ter",
    r"\bCholmondeley\b": "Chumley",
    r"\bHappisburgh\b": "Haysboro",
    r"\bMousehole\b": "Mow-zull",
    r"\bFowey\b": "Foy",
    r"\bGloucester\b": "Gloss-ter",
    r"\bWorcester\b": "Wuss-ter",
    r"\bLeicester\b": "Less-ter",
    r"\bkmradio\b": "K M Radio",
}


def preprocess_uk_pronunciation(text: str) -> str:
    """Normalize UK proper nouns, currency, and punctuation for natural Orpheus prosody."""
    text = re.sub(r"£(\d+)\.(\d{2})\b", r"\1 pounds \2", text)
    text = re.sub(r"£(\d+)\b", r"\1 pounds", text)
    # Replace Google-TTS-style ellipses and em-dashes with clean natural punctuation
    text = re.sub(r"(?:\.{2,}|\u2026)\s*$", ".", text.strip())
    text = re.sub(r"\s*(?:\.{2,}|\u2026)\s*", ", ", text)
    text = re.sub(r"\s*[\u2014\u2013]\s*", ", ", text)
    text = re.sub(r",\s*,+", ", ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    for pattern, phonetic in UK_PRONUNCIATION_MAP.items():
        text = re.sub(pattern, phonetic, text, flags=re.IGNORECASE)
    return text


class OrpheusMultiLoraEngine:
    """vLLM AsyncLLMEngine with multi-LoRA support and CPU SNAC decoding."""

    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
        snac_src = SNAC_MODEL_PATH if os.path.isdir(SNAC_MODEL_PATH) else "hubertsiuzdak/snac_24khz"
        self.snac = SNAC.from_pretrained(snac_src).eval().to("cpu")

        self.max_model_len = int(os.getenv("MAX_MODEL_LEN", "2048"))
        engine_args = AsyncEngineArgs(
            model=BASE_MODEL,
            tokenizer=BASE_MODEL,
            dtype="bfloat16",
            max_model_len=self.max_model_len,
            gpu_memory_utilization=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.65")),
            enable_lora=True,
            max_loras=int(os.getenv("MAX_GPU_LORAS", "4")),
            max_cpu_loras=int(os.getenv("MAX_CPU_LORAS", "16")),
            max_lora_rank=64,
        )
        self.llm = AsyncLLMEngine.from_engine_args(engine_args)
        self._rvc_proc: subprocess.Popen | None = None
        self._rvc_lock = asyncio.Lock()

    def _run_rvc_sync(self, payload: dict) -> None:
        if self._rvc_proc is None or self._rvc_proc.poll() is not None:
            self._rvc_proc = subprocess.Popen(
                [RVC_PYTHON, "-u", RVC_WORKER_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        assert self._rvc_proc.stdin is not None and self._rvc_proc.stdout is not None
        self._rvc_proc.stdin.write(json.dumps(payload) + "\n")
        self._rvc_proc.stdin.flush()
        while True:
            line = self._rvc_proc.stdout.readline()
            if not line:
                raise RuntimeError("RVC worker exited unexpectedly")
            s = line.strip()
            if s.startswith("{") and '"ok"' in s:
                res = json.loads(s)
                if not res.get("ok"):
                    raise RuntimeError(f"RVC inference failed: {res.get('error')}")
                return

    def _build_prompt_ids(self, text: str, speaker_tag: str | None = None) -> list[int]:
        """Match train_orpheus.py prompt convention including START_OF_SPEECH."""
        formatted = f"{speaker_tag}: {text}" if speaker_tag else text
        text_ids = self.tokenizer.encode(formatted, add_special_tokens=False)
        return [
            START_OF_HUMAN,
            BOS_ID,
            *text_ids,
            EOT_ID,
            END_OF_HUMAN,
            START_OF_AI,
            START_OF_SPEECH,
        ]

    def _decode_snac(self, output_ids: list[int]) -> np.ndarray:
        if START_OF_SPEECH in output_ids:
            idx = len(output_ids) - 1 - output_ids[::-1].index(START_OF_SPEECH)
            output_ids = output_ids[idx + 1 :]
        codes = [
            t - AUDIO_CODE_BASE
            for t in output_ids
            if AUDIO_CODE_BASE <= t < AUDIO_CODE_BASE + 7 * 4096
        ]
        num_frames = len(codes) // 7
        if num_frames == 0:
            raise RuntimeError("No valid SNAC audio frames generated")
        codes = codes[: num_frames * 7]

        l0, l1, l2 = [], [], []
        for i in range(num_frames):
            base = 7 * i
            l0.append(codes[base])
            l1.append(codes[base + 1] - 4096)
            l2.append(codes[base + 2] - 2 * 4096)
            l2.append(codes[base + 3] - 3 * 4096)
            l1.append(codes[base + 4] - 4 * 4096)
            l2.append(codes[base + 5] - 5 * 4096)
            l2.append(codes[base + 6] - 6 * 4096)

        with torch.inference_mode():
            layers = [
                torch.tensor(l0, dtype=torch.int32).clamp(0, 4095).unsqueeze(0),
                torch.tensor(l1, dtype=torch.int32).clamp(0, 4095).unsqueeze(0),
                torch.tensor(l2, dtype=torch.int32).clamp(0, 4095).unsqueeze(0),
            ]
            audio = self.snac.decode(layers).squeeze().cpu().numpy()
        return np.clip(audio, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def split_sentences(text: str, max_chars: int = 200) -> list[str]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        chunks, buf = [], ""
        for sent in sentences:
            if buf and len(buf) + len(sent) + 1 > max_chars:
                chunks.append(buf)
                buf = sent
            else:
                buf = f"{buf} {sent}".strip() if buf else sent
        if buf:
            chunks.append(buf)
        return chunks or [text.strip()]

    async def synthesize_longform(
        self,
        text: str,
        presenter: str = "sam_reid",
        seed: int = 42,
        temperature: float | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
    ) -> tuple[bytes, float, int]:
        presenter = (presenter or "sam_reid").strip().lower()
        if presenter not in VERIFIED_PRESENTERS:
            presenter = "sam_reid"
        clean_text = preprocess_uk_pronunciation(text)
        # Single-pass up to 380 chars (~60-65 words) preserves natural breath arcs & room tone
        chunks = self.split_sentences(clean_text, max_chars=380)

        rvc_cfg = PRESENTER_RVC.get(presenter)
        use_rvc = bool(
            rvc_cfg
            and os.path.isfile(rvc_cfg["model_path"])
            and os.path.isfile(RVC_PYTHON)
        )
        synth_presenter = rvc_cfg["driver_presenter"] if use_rvc else presenter

        lora_req = None
        prompt_tag = synth_presenter
        if synth_presenter in PRESENTER_LORAS:
            lora_id, lora_path, prompt_tag = PRESENTER_LORAS[synth_presenter]
            lora_req = LoRARequest(synth_presenter, lora_id, lora_path)

        base_temp = temperature if temperature is not None else float(os.getenv("ORPHEUS_TEMPERATURE", "0.56"))
        base_top_p = top_p if top_p is not None else float(os.getenv("ORPHEUS_TOP_P", "0.95"))
        base_rep = repetition_penalty if repetition_penalty is not None else float(os.getenv("ORPHEUS_REP_PENALTY", "1.10"))

        async def run_chunk(chunk_text: str) -> np.ndarray:
            req_id = f"{presenter}-{uuid.uuid4().hex}"
            prompt_ids = self._build_prompt_ids(chunk_text, speaker_tag=prompt_tag)
            safe_max_tokens = max(512, min(1900, self.max_model_len - len(prompt_ids) - 16))
            sampling = SamplingParams(
                temperature=base_temp,
                top_p=base_top_p,
                repetition_penalty=base_rep,
                max_tokens=safe_max_tokens,
                stop_token_ids=[END_OF_SPEECH, END_OF_AI],
                seed=seed,
            )
            final_output = None
            try:
                async for out in self.llm.generate(
                    {"prompt_token_ids": prompt_ids}, sampling, req_id, lora_request=lora_req
                ):
                    final_output = out
            except AsyncEngineDeadError:
                os._exit(1)
            return self._decode_snac(list(final_output.outputs[0].token_ids))

        wav_arrays = await asyncio.gather(*(run_chunk(c) for c in chunks))

        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for idx, arr in enumerate(wav_arrays):
                p = os.path.join(tmp, f"chunk_{idx:03d}.wav")
                sf.write(p, arr, 24000, subtype="PCM_16")
                paths.append(p)

            out_path = os.path.join(tmp, "stitched.wav")
            if len(paths) == 1:
                # Trim only outer dead air; NEVER delete internal breaths inside sentences
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", paths[0],
                        "-af",
                        "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-48dB,"
                        "areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-48dB,areverse,"
                        "afade=t=in:d=0.008,apad=pad_dur=0.08",
                        "-ar", "24000", "-ac", "1", out_path,
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            else:
                cmd = ["ffmpeg", "-y"]
                for p in paths:
                    cmd += ["-i", p]
                filters = []
                concat_inputs = []
                for i in range(len(paths)):
                    pad_tail = ",apad=pad_dur=0.22" if i < len(paths) - 1 else ",apad=pad_dur=0.08"
                    filters.append(
                        f"[{i}:a]silenceremove=start_periods=1:start_duration=0.02:start_threshold=-48dB,"
                        f"areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-48dB,areverse,"
                        f"afade=t=in:d=0.008{pad_tail}[c{i}]"
                    )
                    concat_inputs.append(f"[c{i}]")
                filters.append(f"{''.join(concat_inputs)}concat=n={len(paths)}:v=0:a=1[out]")
                cmd += [
                    "-filter_complex",
                    ";".join(filters),
                    "-map",
                    "[out]",
                    "-ar",
                    "24000",
                    "-ac",
                    "1",
                    out_path,
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            if use_rvc:
                rvc_out = os.path.join(tmp, "rvc_out.wav")
                payload = {
                    "in_path": out_path,
                    "out_path": rvc_out,
                    "model_path": rvc_cfg["model_path"],
                    "index_path": rvc_cfg["index_path"],
                    "f0up_key": rvc_cfg["f0up_key"],
                    "index_rate": rvc_cfg["index_rate"],
                    "protect": rvc_cfg["protect"],
                    "rms_mix_rate": rvc_cfg["rms_mix_rate"],
                    "filter_radius": rvc_cfg["filter_radius"],
                }
                async with self._rvc_lock:
                    await asyncio.to_thread(self._run_rvc_sync, payload)
                out_path = rvc_out

            info = sf.info(out_path)
            with open(out_path, "rb") as f:
                wav_bytes = f.read()
            return wav_bytes, round(info.duration, 3), len(chunks)

    async def synthesize_duo_turns(
        self,
        turns: list[dict],
        seed: int = 42,
        temperature: float | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
    ) -> tuple[bytes, float, int]:
        """Synthesize multi-speaker duo turns inside a single GPU job and stitch cleanly at uniform sample rate."""
        valid_turns = [
            (
                (t.get("presenter") or "sam_reid").strip().lower(),
                (t.get("text") or "").strip(),
            )
            for t in turns
            if (t.get("text") or "").strip()
        ]
        if not valid_turns:
            raise ValueError("No valid turns provided for batched duo synthesis")

        rendered = await asyncio.gather(
            *(
                self.synthesize_longform(
                    text=t_text,
                    presenter=t_pres,
                    seed=seed + idx,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                )
                for idx, (t_pres, t_text) in enumerate(valid_turns)
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            max_sr = 24000
            total_chunks = 0
            for idx, (wav_bytes, _, n_chunks) in enumerate(rendered):
                p = os.path.join(tmp, f"turn_{idx:02d}.wav")
                with open(p, "wb") as f:
                    f.write(wav_bytes)
                sr = sf.info(p).samplerate
                if sr > max_sr:
                    max_sr = sr
                total_chunks += n_chunks
                paths.append(p)

            out_path = os.path.join(tmp, "duo_stitched.wav")
            if len(paths) == 1:
                out_path = paths[0]
            else:
                cmd = ["ffmpeg", "-y"]
                for p in paths:
                    cmd += ["-i", p]
                filters = []
                concat_inputs = []
                for i in range(len(paths)):
                    pad_tail = ",apad=pad_dur=0.16" if i < len(paths) - 1 else ",apad=pad_dur=0.08"
                    filters.append(
                        f"[{i}:a]aresample={max_sr},aformat=channel_layouts=mono,"
                        f"silenceremove=start_periods=1:start_duration=0.02:start_threshold=-48dB,"
                        f"areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-48dB,areverse,"
                        f"afade=t=in:d=0.008{pad_tail}[t{i}]"
                    )
                    concat_inputs.append(f"[t{i}]")
                filters.append(f"{''.join(concat_inputs)}concat=n={len(paths)}:v=0:a=1[out]")
                cmd += [
                    "-filter_complex",
                    ";".join(filters),
                    "-map",
                    "[out]",
                    "-ar",
                    str(max_sr),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    out_path,
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            info = sf.info(out_path)
            with open(out_path, "rb") as f:
                wav_bytes = f.read()
            return wav_bytes, round(info.duration, 3), total_chunks

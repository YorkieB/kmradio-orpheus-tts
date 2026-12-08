"""RunPod Serverless Queue handler for KM Radio Orpheus 3B TTS."""

import os
import time
import uuid

import boto3
from botocore.config import Config
import runpod

from engine import OrpheusMultiLoraEngine

engine = OrpheusMultiLoraEngine()

R2_ENDPOINT_URL = os.environ["R2_ENDPOINT_URL"]
R2_ACCESS_KEY_ID = os.environ["R2_ACCESS_KEY_ID"]
R2_SECRET_ACCESS_KEY = os.environ["R2_SECRET_ACCESS_KEY"]
R2_BUCKET_NAME = os.getenv("R2_BUCKET_NAME", "kmradio-tts-audio")
URL_TTL_SECONDS = int(os.getenv("R2_URL_TTL_SECONDS", "900"))

s3_client = boto3.client(
    "s3",
    endpoint_url=R2_ENDPOINT_URL,
    aws_access_key_id=R2_ACCESS_KEY_ID,
    aws_secret_access_key=R2_SECRET_ACCESS_KEY,
    region_name="auto",
    config=Config(signature_version="s3v4"),
)


async def handler(job: dict) -> dict:
    """Synthesize speech (single-turn or batched duo) with Orpheus Multi-LoRA/RVC, upload WAV to R2, return presigned URL."""
    job_input = job.get("input") or {}
    turns = job_input.get("turns")
    text = (job_input.get("text") or "").strip()
    if not turns and not text:
        return {"error": "Missing required 'text' or 'turns' field in input"}

    presenter = (job_input.get("presenter") or ("breakfast" if turns else "sam_reid")).strip().lower()
    mode = (job_input.get("mode") or "link").strip().lower()
    seed = int(job_input.get("seed") or 42)
    temperature = job_input.get("temperature")
    top_p = job_input.get("top_p")
    repetition_penalty = job_input.get("repetition_penalty")

    t0 = time.monotonic()
    if isinstance(turns, list) and len(turns) > 0:
        wav_bytes, duration_sec, num_chunks = await engine.synthesize_duo_turns(
            turns=turns,
            seed=seed,
            temperature=float(temperature) if temperature is not None else None,
            top_p=float(top_p) if top_p is not None else None,
            repetition_penalty=float(repetition_penalty) if repetition_penalty is not None else None,
        )
    else:
        wav_bytes, duration_sec, num_chunks = await engine.synthesize_longform(
            text=text,
            presenter=presenter,
            seed=seed,
            temperature=float(temperature) if temperature is not None else None,
            top_p=float(top_p) if top_p is not None else None,
            repetition_penalty=float(repetition_penalty) if repetition_penalty is not None else None,
        )

    object_key = f"{presenter}/{mode}/{int(time.time())}_{uuid.uuid4().hex[:8]}.wav"
    s3_client.put_object(
        Bucket=R2_BUCKET_NAME,
        Key=object_key,
        Body=wav_bytes,
        ContentType="audio/wav",
    )

    presigned_url = s3_client.generate_presigned_url(
        "get_object",
        Params={"Bucket": R2_BUCKET_NAME, "Key": object_key},
        ExpiresIn=URL_TTL_SECONDS,
    )

    return {
        "audio_url": presigned_url,
        "duration_sec": duration_sec,
        "presenter": presenter,
        "chunks": num_chunks,
        "bytes": len(wav_bytes),
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }


runpod.serverless.start({"handler": handler})

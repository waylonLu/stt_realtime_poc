import asyncio
import json
import websockets
import time
import logging
import tracemalloc
import numpy as np
import os
import ssl
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)

# Environment variables with defaults
host = os.environ.get("HOST", "0.0.0.0")
port = int(os.environ.get("PORT", "10095"))
asr_model = os.environ.get("ASR_MODEL", "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch")
asr_model_revision = os.environ.get("ASR_MODEL_REVISION", "v2.0.4")
asr_model_online = os.environ.get("ASR_MODEL_ONLINE", "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online")
asr_model_online_revision = os.environ.get("ASR_MODEL_ONLINE_REVISION", "v2.0.4")
vad_model = os.environ.get("VAD_MODEL", "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch")
vad_model_revision = os.environ.get("VAD_MODEL_REVISION", "v2.0.4")
punc_model = os.environ.get("PUNC_MODEL", "iic/punc_ct-transformer_zh-cn-common-vad_realtime-vocab272727")
punc_model_revision = os.environ.get("PUNC_MODEL_REVISION", "v2.0.4")
ngpu = int(os.environ.get("NGPU", "1"))
device = os.environ.get("DEVICE", "cuda")
ncpu = int(os.environ.get("NCPU", "4"))
certfile = os.environ.get("CERTFILE")
keyfile = os.environ.get("KEYFILE")
hub = os.environ.get("HUB", "ms")
if hub == "ms":
    os.environ["MODELSCOPE_CACHE"] = os.environ.get("MODELSCOPE_DIR")
elif hub == "hf":
    os.environ["HF_HOME"] = os.environ.get("HUGGINGFACE_DIR")

websocket_users = set()

print('asr_model_online:', asr_model_online)

print("model loading")
from funasr import AutoModel

# asr
model_asr_kwargs = {
    "model": asr_model,
    "model_revision": asr_model_revision,
    "ngpu": ngpu,
    "ncpu": ncpu,
    "device": device,
    "disable_pbar": True,
    "disable_log": True,
}
model_asr = AutoModel(**model_asr_kwargs)

# asr_online
model_asr_streaming_kwargs = {
    "model": asr_model_online,
    "model_revision": asr_model_online_revision,
    "hub": hub,
    "ngpu": ngpu,
    "ncpu": ncpu,
    "device": device,
    "disable_pbar": True,
    "disable_log": True,
}
model_asr_streaming = AutoModel(**model_asr_streaming_kwargs)

# vad
model_vad_kwargs = {
    "model": vad_model,
    "model_revision": vad_model_revision,
    "ngpu": ngpu,
    "ncpu": ncpu,
    "device": device,
    "disable_pbar": True,
    "disable_log": True,
    # "chunk_size": 60,
}
model_vad = AutoModel(**model_vad_kwargs)

if punc_model != "":
    model_punc_kwargs = {
        "model": punc_model,
        "model_revision": punc_model_revision,
        "ngpu": ngpu,
        "ncpu": ncpu,
        "device": device,
        "disable_pbar": True,
        "disable_log": True,
    }
    model_punc = AutoModel(**model_punc_kwargs)
else:
    model_punc = None

print("model loaded! only support one client at the same time now!!!!")

async def ws_reset(websocket):
    print("ws reset now, total num is ", len(websocket_users))

    websocket.status_dict_asr_online["cache"] = {}
    websocket.status_dict_asr_online["is_final"] = True
    websocket.status_dict_vad["cache"] = {}
    websocket.status_dict_vad["is_final"] = True
    websocket.status_dict_punc["cache"] = {}

    await websocket.close()


async def clear_websocket():
    for websocket in websocket_users:
        await ws_reset(websocket)
    websocket_users.clear()


async def ws_serve(websocket):
    frames = []
    frames_asr = []
    frames_asr_online = []
    global websocket_users
    # await clear_websocket()
    websocket_users.add(websocket)
    websocket.status_dict_asr = {}
    websocket.status_dict_asr_online = {"cache": {}, "is_final": False}
    websocket.status_dict_vad = {"cache": {}, "is_final": False}
    websocket.status_dict_punc = {"cache": {}}
    websocket.chunk_interval = 10
    websocket.vad_pre_idx = 0
    speech_start = False
    speech_end_i = -1
    websocket.wav_name = "microphone"
    websocket.mode = "2pass"
    # print("new user connected", flush=True)
    logging.info(f"new user connected..........")

    try:
        async for message in websocket:
            if isinstance(message, str):
                messagejson = json.loads(message)
                logging.info(f"Received JSON: {messagejson}")

                if "is_speaking" in messagejson:
                    websocket.is_speaking = messagejson["is_speaking"]
                    websocket.status_dict_asr_online["is_final"] = not websocket.is_speaking
                if "chunk_interval" in messagejson:
                    websocket.chunk_interval = messagejson["chunk_interval"]
                if "wav_name" in messagejson:
                    websocket.wav_name = messagejson.get("wav_name")
                if "chunk_size" in messagejson:
                    chunk_size = messagejson["chunk_size"]
                    if isinstance(chunk_size, str):
                        chunk_size = chunk_size.split(",")
                    websocket.status_dict_asr_online["chunk_size"] = [int(x) for x in chunk_size]
                if "encoder_chunk_look_back" in messagejson:
                    websocket.status_dict_asr_online["encoder_chunk_look_back"] = messagejson[
                        "encoder_chunk_look_back"
                    ]
                if "decoder_chunk_look_back" in messagejson:
                    websocket.status_dict_asr_online["decoder_chunk_look_back"] = messagejson[
                        "decoder_chunk_look_back"
                    ]
                if "hotwords" in messagejson:
                    websocket.status_dict_asr["hotword"] = messagejson["hotwords"]
                if "mode" in messagejson:
                    websocket.mode = messagejson["mode"]

            websocket.status_dict_vad["chunk_size"] = int(
                websocket.status_dict_asr_online["chunk_size"][1] * 60 / websocket.chunk_interval
            )
            
            if len(frames_asr_online) > 0 or len(frames_asr) >= 0 or not isinstance(message, str):
                if not isinstance(message, str):
                    frames.append(message)
                    duration_ms = len(message) // 32
                    websocket.vad_pre_idx += duration_ms

                    # asr online
                    frames_asr_online.append(message)
                    websocket.status_dict_asr_online["is_final"] = speech_end_i != -1
                    if (
                        len(frames_asr_online) % websocket.chunk_interval == 0
                        or websocket.status_dict_asr_online["is_final"]
                    ):
                        if websocket.mode == "2pass" or websocket.mode == "online":
                            audio_in = b"".join(frames_asr_online)
                            try:
                                await async_asr_online(websocket, audio_in)
                            except:
                                print(f"error in asr streaming, {websocket.status_dict_asr_online}")
                                logging.exception("Exception in async_asr_online")
                        frames_asr_online = []
                    if speech_start:
                        frames_asr.append(message)
                    # vad online
                    try:
                        speech_start_i, speech_end_i = await async_vad(websocket, message)
                    except:
                        print("error in vad")
                        logging.exception("Exception in async_vad")
                    if speech_start_i != -1:
                        speech_start = True
                        beg_bias = (websocket.vad_pre_idx - speech_start_i) // duration_ms
                        frames_pre = frames[-beg_bias:]
                        frames_asr = []
                        frames_asr.extend(frames_pre)
                        logging.info(f"speech_start detected, frames_asr length: {len(frames_asr)}")
                # asr punc offline
                if speech_end_i != -1 or not websocket.is_speaking:
                    # print("vad end point")
                    if websocket.mode == "2pass" or websocket.mode == "offline":
                        audio_in = b"".join(frames_asr)
                        try:
                            await async_asr(websocket, audio_in)
                        except:
                            print("error in asr offline")
                            logging.exception("Exception in async_asr")
                    frames_asr = []
                    speech_start = False
                    frames_asr_online = []
                    websocket.status_dict_asr_online["cache"] = {}
                    if not websocket.is_speaking:
                        websocket.vad_pre_idx = 0
                        frames = []
                        websocket.status_dict_vad["cache"] = {}
                    else:
                        frames = frames[-20:]

    except websockets.ConnectionClosed:
        print("ConnectionClosed...", websocket_users, flush=True)
        logging.info(f"ConnectionClosed for websocket: {websocket}")
        await ws_reset(websocket)
        websocket_users.remove(websocket)
    except websockets.InvalidState:
        print("InvalidState...")
        logging.info("InvalidState exception")
    except Exception as e:
        print("Exception:", e)
        logging.exception("Exception in ws_serve")

async def async_vad(websocket, audio_in):

    segments_result = model_vad.generate(input=audio_in, **websocket.status_dict_vad)[0]["value"]
    # print(segments_result)

    speech_start = -1
    speech_end = -1

    if len(segments_result) == 0 or len(segments_result) > 1:
        return speech_start, speech_end
    if segments_result[0][0] != -1:
        speech_start = segments_result[0][0]
    if segments_result[0][1] != -1:
        speech_end = segments_result[0][1]
    return speech_start, speech_end


async def async_asr(websocket, audio_in):
    if len(audio_in) > 0:
        # print(len(audio_in))
        rec_result = model_asr.generate(input=audio_in, **websocket.status_dict_asr)[0]
        # print("offline_asr, ", rec_result)
        if model_punc is not None and len(rec_result["text"]) > 0:
            # print("offline, before punc", rec_result, "cache", websocket.status_dict_punc)
            rec_result = model_punc.generate(
                input=rec_result["text"], **websocket.status_dict_punc
            )[0]
            # print("offline, after punc", rec_result)
        if len(rec_result["text"]) > 0:
            # print("offline", rec_result)
            mode = "2pass-offline" if "2pass" in websocket.mode else websocket.mode
            message = json.dumps(
                {
                    "mode": mode,
                    "text": rec_result["text"],
                    "wav_name": websocket.wav_name,
                    "is_final": websocket.is_speaking,
                }
            )
            await websocket.send(message)

    else:
        mode = "2pass-offline" if "2pass" in websocket.mode else websocket.mode
        message = json.dumps(
            {
                "mode": mode,
                "text": "",
                "wav_name": websocket.wav_name,
                "is_final": websocket.is_speaking,
            }
        )
        await websocket.send(message)    

async def async_asr_online(websocket, audio_in):
    if len(audio_in) > 0:
        # print(websocket.status_dict_asr_online.get("is_final", False))
        rec_result = model_asr_streaming.generate(
            input=audio_in, **websocket.status_dict_asr_online
        )[0]
        # print("online, ", rec_result)
        if websocket.mode == "2pass" and websocket.status_dict_asr_online.get("is_final", False):
            return
            #     websocket.status_dict_asr_online["cache"] = dict()
        if len(rec_result["text"]):
            mode = "2pass-online" if "2pass" in websocket.mode else websocket.mode
            message = json.dumps(
                {
                    "mode": mode,
                    "text": rec_result["text"],
                    "wav_name": websocket.wav_name,
                    "is_final": websocket.is_speaking,
                }
            )
            await websocket.send(message)
async def main():
    if certfile is not None and certfile:
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_cert = certfile
        ssl_key = keyfile
        ssl_context.load_cert_chain(ssl_cert, keyfile=ssl_key)
        start_server = await websockets.serve(
            ws_serve, host, port, ping_interval=None, ssl=ssl_context
        )
    else:
        start_server = await websockets.serve(
            ws_serve, host, port, ping_interval=None
        )
    print(f"WebSocket server started at ws://{host}:{port}")
    await start_server.wait_closed()

if __name__ == "__main__":
    asyncio.run(main())
    
# python funasr_wss_server.py --port 10095 --asr_model_online FunAudioLLM/SenseVoiceSmall --device cpu --ngpu 0 --hub hf
# python funasr_wss_server.py --port 10095 --asr_model_online dengcunqin/speech_paraformer-large_asr_nat-zh-cantonese-en-16k-vocab8501-online --device cpu --ngpu 0 --hub ms --asr_model_online_revision master

import os
from pathlib import Path

import spaces
import gradio as gr
import torch

from inference import Engine, decode_slices, encode_image

ON_ZERO = os.environ.get('SPACES_ZERO_GPU') is not None
HAS_GPU = ON_ZERO or torch.cuda.is_available()

def find_assets() -> Path:
    local = Path(os.environ.get('MEDIDENO_ASSETS', Path(__file__).parent / 'assets'))
    if local.exists():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(os.environ['MODEL_REPO'], token=os.environ.get('HF_TOKEN')))

ASSETS = find_assets()
CPU = Engine(ASSETS, 'cpu')
GPU = Engine(ASSETS, 'cuda') if HAS_GPU else CPU

def stream(engine: Engine, slices: str):
    try:
        for event in engine.run(decode_slices(slices, engine.n_slices)):
            if event['type'] == 'result':
                event = {**event, 'image': encode_image(event['image'])}
            yield event
    except ValueError as e:
        raise gr.Error(str(e)) from e

@spaces.GPU(duration=20)
def predict(slices: str) -> dict:
    yield from stream(GPU, slices)

def predict_cpu(slices: str) -> dict:
    yield from stream(CPU, slices)

def health() -> dict:
    return {'status': 'ok', 'gpu': HAS_GPU, 'n_slices': CPU.n_slices}

with gr.Blocks(title='MedIDeno API', analytics_enabled=False) as demo:
    gr.Markdown('# MedIDeno API\nModel backend for the MedIDeno demo. Research use only, not for diagnosis.')
    gr.api(predict, api_name='predict', concurrency_limit=1)
    gr.api(predict_cpu, api_name='predict_cpu', concurrency_limit=1)
    gr.api(health, api_name='health', queue=False)

if __name__ == '__main__':
    demo.queue(max_size=20).launch(show_error=True)

import torch
from fastapi import FastAPI
from diffusers import FluxPipeline
from routers import flux_router
from my_token import TOKEN

app = FastAPI(title="Image Generator API")

def load_flux_model():
    print("Загрузка модели FLUX.1-dev...")
    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-dev",
        torch_dtype=torch.bfloat16,
        token=TOKEN
    )
    print("Загрузка uncencored lora")
    pipe.load_lora_weights('enhanceaiteam/Flux-uncensored', weight_name='lora.safetensors')
    pipe.to("cuda")
    pipe.enable_attention_slicing()
    print("✅ Модель готова к работе")
    return pipe

@app.on_event("startup")
def startup_event():
    app.state.pipe = load_flux_model()

app.include_router(flux_router.router, prefix="/model/flux", tags=["generation"])

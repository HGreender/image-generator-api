import io
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from models import GenerationRequest
from logic.flux_logic import generate_image_sync

router = APIRouter(prefix='/flux', tags=['flux'])

def get_pipe(request: Request):
    if not hasattr(request.app.state, 'pipe'):
        raise HTTPException(status_code=503, detail="Model is still loading or failed to load")
    return request.app.state.pipe

@router.post("/generate")
async def flux_generate_image(
    request: Request,
    prompt: str,
    seed: int = 42,
    steps: int = 50,
    guidance_scale: float = 3.5
):
    pipe = get_pipe(request)

    try:
        image = await run_in_threadpool(
            generate_image_sync,
            pipe=pipe,
            prompt=prompt,
            seed=seed,
            steps=steps,
            guidance_scale=guidance_scale
        )

        img_io = io.BytesIO()
        image.save(img_io, format='PNG')
        img_io.seek(0)

        return StreamingResponse(img_io, media_type="image/png")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
